"""Unit tests for CatalogExportImport — mocks DuckDB/Quack/GCS to test logic branches."""

import datetime
import os
import socket
from collections.abc import Generator
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock
from unittest.mock import call
from unittest.mock import patch

import gcsfs
import pandas as pd
import pytest
from gcsfs.retry import HttpError

from ssb_parquedit.catalogexportimport import CatalogExportImport
from ssb_parquedit.connection import DuckDBConnection
from ssb_parquedit.connection import DuckDBGCSFileSystem
from ssb_parquedit.connection import connect
from ssb_parquedit.local import LocalDuckDBConnection
from ssb_parquedit.maintenance import MaintenanceOperations

DB_CONFIG = {
    "host": "team-x.kvekk.svc.cluster.local",
    "data_path": "gs://bucket/data",
    "catalog_name": "test_catalog",
    "metadata_schema": "my_schema",
}


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_conn() -> MagicMock:
    """A MagicMock connection where list_tables() resolves to no tables.

    Keeps export_catalog's flush/merge maintenance loop a no-op so tests can
    focus on the export/import orchestration itself.
    """
    conn = MagicMock()
    conn.execute.return_value.df.return_value = pd.DataFrame({"table_name": []})
    return conn


@pytest.fixture
def closed_conn(conn: LocalDuckDBConnection) -> LocalDuckDBConnection:
    """A connection that has already been closed."""
    conn.close()
    return conn


def _sql_calls(mock_conn: MagicMock) -> list[str]:
    """Flatten conn.sql(...) call args into a list of the SQL strings passed."""
    return [c.args[0] for c in mock_conn.sql.call_args_list]


# ── export_catalog: happy path ────────────────────────────────────────────────


class TestExportCatalogHappyPath:
    def test_uploads_backup_and_returns_expected_path(
        self, mock_conn: MagicMock
    ) -> None:
        mock_conn.sql.return_value.fetchall.return_value = []
        export = CatalogExportImport(mock_conn, DB_CONFIG)

        with patch("ssb_parquedit.catalogexportimport.gcsfs.GCSFileSystem") as fs_cls:
            fs = MagicMock()
            fs_cls.return_value = fs

            result = export.export_catalog(export_path="gs://bucket/backups")

        assert result.startswith("gs://bucket/backups/")
        assert result.endswith("_my_schema.duckdb")
        fs.put.assert_called_once()
        local_path, remote_path = fs.put.call_args.args
        assert remote_path == "gs://bucket/backups/" + os.path.basename(local_path)

    def test_uses_data_path_as_default_export_path(self, mock_conn: MagicMock) -> None:
        mock_conn.sql.return_value.fetchall.return_value = []
        export = CatalogExportImport(mock_conn, DB_CONFIG)

        with patch("ssb_parquedit.catalogexportimport.gcsfs.GCSFileSystem") as fs_cls:
            fs = MagicMock()
            fs_cls.return_value = fs

            export.export_catalog()

        _local_path, remote_path = fs.put.call_args.args
        assert remote_path.startswith("gs://bucket/data/catalog-export/")

    def test_runs_transaction_in_expected_order(self, mock_conn: MagicMock) -> None:
        mock_conn.sql.return_value.fetchall.return_value = []
        export = CatalogExportImport(mock_conn, DB_CONFIG)

        with patch("ssb_parquedit.catalogexportimport.gcsfs.GCSFileSystem"):
            export.export_catalog()

        calls = _sql_calls(mock_conn)
        assert calls[0] == "BEGIN"
        assert (
            calls[1]
            == "ATTACH 'quack:team-x.kvekk.svc.cluster.local' AS catalog_db (DISABLE_SSL TRUE);"
        )
        assert "ATTACH 'duckdb:" in calls[2]
        assert "CREATE SCHEMA IF NOT EXISTS backup.my_schema" in calls[3]
        assert "COMMIT" in calls[-3]
        assert "DETACH catalog_db;" in calls[-2]
        assert "DETACH backup;" in calls[-1]

    def test_copies_every_table_from_the_catalog_schema(
        self, mock_conn: MagicMock
    ) -> None:
        mock_conn.sql.return_value.fetchall.return_value = [
            ("table_a",),
            ("table_b",),
        ]
        export = CatalogExportImport(mock_conn, DB_CONFIG)

        with patch("ssb_parquedit.catalogexportimport.gcsfs.GCSFileSystem"):
            export.export_catalog()

        calls = _sql_calls(mock_conn)
        assert any(
            "CREATE OR REPLACE TABLE backup.my_schema.table_a" in c for c in calls
        )
        assert any(
            "CREATE OR REPLACE TABLE backup.my_schema.table_b" in c for c in calls
        )

    def test_flushes_and_merges_every_table_before_export_one_table(
        self, mock_conn: MagicMock
    ) -> None:
        mock_conn.execute.return_value.df.return_value = pd.DataFrame(
            {"table_name": ["cities"]}
        )
        mock_conn.sql.return_value.fetchall.return_value = []
        export = CatalogExportImport(mock_conn, DB_CONFIG)

        with (
            patch("ssb_parquedit.catalogexportimport.gcsfs.GCSFileSystem"),
            patch.object(MaintenanceOperations, "flush_inlined_table") as flush_mock,
            patch.object(MaintenanceOperations, "merge_adjacent_files") as merge_mock,
        ):
            export.export_catalog()

        flush_mock.assert_called_once_with("cities")
        merge_mock.assert_called_once_with("cities")

    def test_flushes_and_merges_every_table_before_export_more_than_one_tables(
        self, mock_conn: MagicMock
    ) -> None:
        name_list = ["one", "two", "three", "four", "five"]
        mock_conn.execute.return_value.df.return_value = pd.DataFrame(
            {"table_name": name_list}
        )

        mock_conn.sql.return_value.fetchall.return_value = []
        export = CatalogExportImport(mock_conn, DB_CONFIG)

        with (
            patch("ssb_parquedit.catalogexportimport.gcsfs.GCSFileSystem"),
            patch.object(MaintenanceOperations, "flush_inlined_table") as flush_mock,
            patch.object(MaintenanceOperations, "merge_adjacent_files") as merge_mock,
        ):
            export.export_catalog()

        flush_mock.assert_has_calls([call(name) for name in name_list])
        merge_mock.assert_has_calls([call(name) for name in name_list])


# ── export_catalog: failure handling ─────────────────────────────────────────


class TestExportCatalogFailureHandling:
    def test_rolls_back_and_reraises_on_failure(self, mock_conn: MagicMock) -> None:
        def sql_side_effect(query: str, *args: object) -> MagicMock:
            if "CREATE SCHEMA" in query:
                raise RuntimeError("boom")
            return MagicMock()

        mock_conn.sql.side_effect = sql_side_effect
        export = CatalogExportImport(mock_conn, DB_CONFIG)

        with pytest.raises(RuntimeError, match="boom"):
            export.export_catalog()

        assert call("ROLLBACK") in mock_conn.sql.call_args_list

    def test_rollback_failure_is_swallowed(self, mock_conn: MagicMock) -> None:
        def sql_side_effect(query: str, *args: object) -> MagicMock:
            if "ATTACH 'duckdb:" in query:
                raise RuntimeError("boom")
            if query == "ROLLBACK":
                raise RuntimeError("rollback also failed")
            return MagicMock()

        mock_conn.sql.side_effect = sql_side_effect
        export = CatalogExportImport(mock_conn, DB_CONFIG)

        with pytest.raises(RuntimeError, match="boom"):
            export.export_catalog()

    def test_does_not_upload_to_gcs_on_failure(self, mock_conn: MagicMock) -> None:
        def sql_side_effect(query: str, *args: object) -> MagicMock:
            if "CREATE SCHEMA" in query:
                raise RuntimeError("boom")
            return MagicMock()

        mock_conn.sql.side_effect = sql_side_effect
        export = CatalogExportImport(mock_conn, DB_CONFIG)

        with patch("ssb_parquedit.catalogexportimport.gcsfs.GCSFileSystem") as fs_cls:
            fs = MagicMock()
            fs_cls.return_value = fs
            with pytest.raises(RuntimeError):
                export.export_catalog()

        fs.put.assert_not_called()


# ── import_catalog ────────────────────────────────────────────────────────────


def _import_conn(
    backup_tables: list[str],
    target_tables: list[str],
    versions: dict[str, list[str]] | None = None,
    fail_on: str | None = None,
) -> MagicMock:
    """Mock connection answering the catalog-version and table-listing queries.

    ``versions`` maps "from_backup"/"restore_db" to the successive versions
    returned for that database (the last one repeats). ``fail_on`` makes any
    query containing that substring raise ``RuntimeError("boom")``.
    """
    versions = versions or {"from_backup": ["1.1"], "restore_db": ["1.1"]}
    remaining = {db: list(v) for db, v in versions.items()}
    conn = MagicMock()

    def sql_side_effect(query: str, *args: object) -> MagicMock:
        if fail_on is not None and fail_on in query:
            raise RuntimeError("boom")
        result = MagicMock()
        if "ducklake_metadata" in query:
            db = "from_backup" if "from_backup." in query else "restore_db"
            seq = remaining[db]
            version = seq.pop(0) if len(seq) > 1 else seq[0]
            result.fetchall.return_value = [(version,)]
        elif "duckdb_tables()" in query:
            tables = backup_tables if "'from_backup'" in query else target_tables
            result.fetchall.return_value = [(t,) for t in tables]
        return result

    conn.sql.side_effect = sql_side_effect
    return conn


@pytest.fixture
def no_download() -> Generator[MagicMock]:
    """Skip fetching the backup file in import_catalog."""
    with patch.object(CatalogExportImport, "_download_backup") as download:
        yield download


class TestImportCatalogValidation:
    def test_raises_when_db_config_none(self, mock_conn: MagicMock) -> None:
        import_ = CatalogExportImport(mock_conn, None)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="db_config is not initialized"):
            import_.import_catalog("gs://bucket/backups/backup.duckdb")


@pytest.mark.usefixtures("no_download")
class TestImportCatalogHappyPath:
    def test_runs_transaction_in_expected_order(self) -> None:
        conn = _import_conn(["table_a"], ["table_a"])
        CatalogExportImport(conn, DB_CONFIG).import_catalog("/tmp/backup.duckdb")

        calls = _sql_calls(conn)
        assert (
            calls[0]
            == "ATTACH 'quack:team-x.kvekk.svc.cluster.local' AS restore_db (DISABLE_SSL TRUE);"
        )
        assert calls[1].startswith("ATTACH 'duckdb:")
        assert calls[1].endswith("backup.duckdb' AS from_backup;")
        assert calls.index("BEGIN") < calls.index("COMMIT")
        assert calls[-2:] == ["DETACH from_backup;", "DETACH restore_db;"]

    def test_replaces_rows_of_shared_tables(self) -> None:
        conn = _import_conn(["table_a", "table_b"], ["table_a", "table_b"])
        CatalogExportImport(conn, DB_CONFIG).import_catalog("/tmp/backup.duckdb")

        calls = _sql_calls(conn)
        for table in ("table_a", "table_b"):
            assert any(f"DELETE FROM restore_db.my_schema.{table}" in c for c in calls)
            assert any(
                f"INSERT INTO restore_db.my_schema.{table} BY NAME" in c for c in calls
            )

    def test_creates_backup_only_and_drops_target_only_tables(self) -> None:
        conn = _import_conn(["shared", "inlined"], ["shared", "stale"])
        CatalogExportImport(conn, DB_CONFIG).import_catalog("/tmp/backup.duckdb")

        calls = _sql_calls(conn)
        assert any("CREATE TABLE restore_db.my_schema.inlined AS" in c for c in calls)
        assert "DROP TABLE restore_db.my_schema.stale" in calls
        assert not any("DELETE FROM restore_db.my_schema.inlined" in c for c in calls)

    def test_same_version_skips_migration(self) -> None:
        conn = _import_conn(["t"], ["t"])
        CatalogExportImport(conn, DB_CONFIG).import_catalog("/tmp/backup.duckdb")

        assert not any("AUTOMATIC_MIGRATION" in c for c in _sql_calls(conn))

    def test_migrates_older_backup_before_copying(self) -> None:
        conn = _import_conn(
            ["t"],
            ["t"],
            versions={"from_backup": ["1.0", "1.1"], "restore_db": ["1.1"]},
        )
        CatalogExportImport(conn, DB_CONFIG).import_catalog("/tmp/backup.duckdb")

        calls = _sql_calls(conn)
        migrate = next(i for i, c in enumerate(calls) if "AUTOMATIC_MIGRATION" in c)
        assert "ATTACH 'ducklake:" in calls[migrate]
        assert "METADATA_SCHEMA my_schema" in calls[migrate]
        assert calls.index("BEGIN") > migrate

    def test_raises_when_migration_does_not_reach_target_version(self) -> None:
        conn = _import_conn(
            ["t"],
            ["t"],
            versions={"from_backup": ["1.2"], "restore_db": ["1.1"]},
        )
        with pytest.raises(RuntimeError, match=r"Cannot import a DuckLake 1\.2 backup"):
            CatalogExportImport(conn, DB_CONFIG).import_catalog("/tmp/backup.duckdb")

        calls = _sql_calls(conn)
        assert "BEGIN" not in calls
        assert calls[-1] == "DETACH restore_db;"


class TestDownloadBackup:
    def test_gcs_path_uses_gcsfs(self) -> None:
        with patch("ssb_parquedit.catalogexportimport.gcsfs.GCSFileSystem") as fs_cls:
            CatalogExportImport._download_backup("gs://bucket/b.duckdb", "/tmp/x")
        fs_cls.return_value.get.assert_called_once_with(
            "gs://bucket/b.duckdb", "/tmp/x"
        )

    def test_local_path_is_copied(self, tmp_path: Path) -> None:
        src = tmp_path / "src.duckdb"
        src.write_bytes(b"data")
        dst = tmp_path / "dst.duckdb"
        CatalogExportImport._download_backup(str(src), str(dst))
        assert dst.read_bytes() == b"data"


@pytest.mark.usefixtures("no_download")
class TestImportCatalogFailureHandling:
    def test_rolls_back_and_reraises_on_failure(self) -> None:
        conn = _import_conn(["t"], ["t"], fail_on="INSERT INTO")

        with pytest.raises(RuntimeError, match="boom"):
            CatalogExportImport(conn, DB_CONFIG).import_catalog("/tmp/backup.duckdb")

        calls = _sql_calls(conn)
        assert "ROLLBACK" in calls
        assert "COMMIT" not in calls
        assert calls[-1] == "DETACH restore_db;"

    def test_rollback_failure_is_swallowed(self) -> None:
        """If ROLLBACK itself raises, the original exception must still propagate."""
        conn = _import_conn(["t"], ["t"], fail_on="INSERT INTO")
        inner = conn.sql.side_effect

        def sql_side_effect(query: str, *args: object) -> MagicMock:
            if query == "ROLLBACK":
                raise RuntimeError("rollback also failed")
            return inner(query, *args)  # type: ignore[no-any-return]

        conn.sql.side_effect = sql_side_effect

        with pytest.raises(RuntimeError, match="boom"):
            CatalogExportImport(conn, DB_CONFIG).import_catalog("/tmp/backup.duckdb")


class TestImportCatalogFromOlderDuckLake:
    """Regression: importing a DuckLake 1.0 backup into a 1.1 catalog on Quack."""

    @pytest.fixture(autouse=True)
    def anonymous_gcs(self) -> Generator[None]:
        """Avoid gcsfs probing for GCP credentials, which is slow off-cluster."""
        with patch(
            "ssb_parquedit.connection.DuckDBGCSFileSystem",
            partial(DuckDBGCSFileSystem, token="anon"),
        ):
            yield

    @pytest.fixture
    def quack_config(self, tmp_path: Path) -> Generator[dict[str, str]]:
        with socket.socket() as s:
            s.bind(("localhost", 0))
            port = s.getsockname()[1]
        uri = f"quack:localhost:{port}"
        server = connect(("httpfs", "ducklake", "quack"))
        server.sql(f"ATTACH '{tmp_path / 'meta.duckdb'}' AS meta; USE meta")
        server.sql(f"CALL quack_serve('{uri}', token='test-token')")
        yield {
            "host": f"localhost:{port}",
            "token": "test-token",
            "data_path": str(tmp_path / "data"),
            "catalog_name": "lake",
            "metadata_schema": "team_x",
        }
        server.sql(f"CALL quack_stop('{uri}')")
        server.close()

    def test_imports_and_migrates_v10_backup(
        self, quack_config: dict[str, str], tmp_path: Path
    ) -> None:
        backup = tmp_path / "backup.duckdb"
        src = connect(("ducklake",))
        src.sql(f"""
            ATTACH 'ducklake:{backup}' AS src (
                DATA_PATH '{tmp_path / "data"}', METADATA_SCHEMA team_x,
                DUCKLAKE_VERSION '1.0', DATA_INLINING_ROW_LIMIT 300
            )
        """)
        src.sql("CREATE TABLE src.cities AS SELECT range AS id FROM range(10)")
        src.sql("DETACH src")
        src.close()
        backup_bytes = backup.read_bytes()

        conn = DuckDBConnection(quack_config)
        CatalogExportImport(conn, quack_config).import_catalog(str(backup))
        conn.close()

        assert backup.read_bytes() == backup_bytes
        conn = DuckDBConnection(quack_config)
        try:
            assert conn.sql("SELECT count(*) FROM cities").fetchall() == [(10,)]
        finally:
            conn.close()


# ── CatalogExportImport ──────────────────────────────────────────────────────────────────
class TestCatalogExportImport:

    def test_export_catalog_db_config_is_none(
        self, mock_conn: DuckDBConnection
    ) -> None:
        cei = CatalogExportImport(mock_conn, None)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="db_config is not initialized"):
            cei.export_catalog()

    @patch("ssb_parquedit.catalogexportimport.gcsfs.GCSFileSystem")
    @patch("ssb_parquedit.catalogexportimport.datetime.datetime")
    def test_export_catalog_db_config_is_some(
        self,
        mock_time: datetime.datetime,
        _mock_gcfs: gcsfs.GCSFileSystem,
        mock_conn: DuckDBConnection,
    ) -> None:
        db_config = MagicMock()
        cei = CatalogExportImport(mock_conn, db_config)
        time = mock_time.now()

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        mock_time.now.strftime.return_value = timestamp  # type: ignore[attr-defined]
        schema = f"{db_config['metadata_schema']}"
        expected_output = (
            f"{db_config['data_path']}/catalog-export/{timestamp}_{schema}.duckdb"
        )

        out = cei.export_catalog()
        assert out == expected_output

    @patch("ssb_parquedit.catalogexportimport.gcsfs.GCSFileSystem")
    def test_export_catalog_missing_bucket(
        self, mock_gcsfs_cls: gcsfs.GCSFileSystem, mock_conn: DuckDBConnection
    ) -> None:
        mock_gcsfs_cls.return_value.put.side_effect = HttpError({"code": 404})
        db_config = MagicMock()
        cei = CatalogExportImport(mock_conn, db_config)
        with pytest.raises(HttpError):
            cei.export_catalog()

    @patch("ssb_parquedit.catalogexportimport.gcsfs.GCSFileSystem")
    def test_export_catalog_no_connection(
        self, _mock_gcsfs: gcsfs.GCSFileSystem, closed_conn: LocalDuckDBConnection
    ) -> None:
        db_config = MagicMock()
        cei = CatalogExportImport(closed_conn, db_config)
        with pytest.raises(RuntimeError):
            cei.export_catalog()
