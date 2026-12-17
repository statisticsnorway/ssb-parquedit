"""Tests for DuckDBConnection - happy path and documented error behavior."""

from unittest.mock import MagicMock
from unittest.mock import patch

import pandas as pd
import pytest

from ssb_parquedit.connection import DuckDBConnection
from ssb_parquedit.connection import DuckDBGCSFileSystem
from ssb_parquedit.local import LocalDuckDBConnection

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def closed_conn(conn: LocalDuckDBConnection) -> LocalDuckDBConnection:
    """A connection that has already been closed."""
    conn.close()
    return conn


# ── Closed connection raises RuntimeError ────────────────────────────────────


class TestClosedConnectionRaisesRuntimeError:
    """After close(), every public method must raise RuntimeError."""

    def test_execute_raises(self, closed_conn: LocalDuckDBConnection) -> None:
        with pytest.raises(RuntimeError, match=r"Connection is closed\."):
            closed_conn.execute("SELECT 1")

    def test_sql_raises(self, closed_conn: LocalDuckDBConnection) -> None:
        with pytest.raises(RuntimeError, match=r"Connection is closed\."):
            closed_conn.sql("SELECT 1")

    def test_register_raises(self, closed_conn: LocalDuckDBConnection) -> None:
        with pytest.raises(RuntimeError, match=r"Connection is closed\."):
            closed_conn.register("staging", [])

    def test_raw_property_raises(self, closed_conn: LocalDuckDBConnection) -> None:
        with pytest.raises(RuntimeError, match=r"Connection is closed\."):
            _ = closed_conn.raw


# ── Happy path ───────────────────────────────────────────────────────────────


class TestConnectionHappyPath:
    """Core connection operations that must work under normal conditions."""

    def test_execute_returns_query_result(self, conn: LocalDuckDBConnection) -> None:
        result = conn.execute("SELECT 42 AS answer")
        assert result.fetchall()[0][0] == 42

    def test_sql_returns_query_result(self, conn: LocalDuckDBConnection) -> None:
        result = conn.sql("SELECT 'hello' AS greeting")
        assert result.fetchall()[0][0] == "hello"

    def test_register_makes_dataframe_queryable(
        self, conn: LocalDuckDBConnection
    ) -> None:
        df = pd.DataFrame({"x": [10, 20, 30]})
        conn.register("tmp_df", df)
        count = conn.execute("SELECT COUNT(*) FROM tmp_df").fetchone()[0]
        assert count == 3

    def test_raw_returns_underlying_connection(
        self, conn: LocalDuckDBConnection
    ) -> None:
        assert conn.raw is not None

    def test_close_twice_does_not_raise(self, conn: LocalDuckDBConnection) -> None:
        conn.close()
        conn.close()  # Second close must be a no-op, not an error


# ── DuckDBConnection ───────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host": "team-x.kvekk.svc.cluster.local",
    "data_path": "gs://bucket/data",
    "catalog_name": "test_catalog",
    "metadata_schema": "my_schema",
}


def _sql_calls(mock_conn: MagicMock) -> list[str]:
    """Flatten conn.sql(...) call args into a list of the SQL strings passed."""
    return [c.args[0] for c in mock_conn.sql.call_args_list]


class TestDuckDBconnection:
    @patch("ssb_parquedit.connection.get_kvekk_token", return_value="tok'en")
    @patch("ssb_parquedit.connection.DuckDBGCSFileSystem")
    @patch("ssb_parquedit.connection.duckdb.connect")
    def test_init(
        self, mock_connect: MagicMock, _mock_gcsf: MagicMock, _mock_token: MagicMock
    ) -> None:
        db_config = DB_CONFIG
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn
        DuckDBConnection(db_config)
        calls = _sql_calls(mock_conn)
        assert mock_connect.call_args.kwargs["config"]["extension_directories"]
        for ext in ("httpfs", "ducklake", "quack"):
            assert f"LOAD {ext}" in calls
        assert not any("INSTALL" in c for c in calls)

        assert (
            "CREATE SECRET kvekk (TYPE quack, TOKEN 'tok''en', "
            f"SCOPE 'quack:{db_config['host']}')"
        ) in calls
        assert f"""
            ATTACH 'ducklake:quack:{db_config["host"]}' AS {db_config["catalog_name"]}
            (DATA_PATH '{db_config["data_path"]}',
            METADATA_SCHEMA {db_config["metadata_schema"]},
            DATA_INLINING_ROW_LIMIT 300,
            META_DISABLE_SSL TRUE);
            """ in calls
        assert f"USE {db_config['catalog_name']}" in calls

    @patch("ssb_parquedit.connection.get_kvekk_token")
    @patch("ssb_parquedit.connection.DuckDBGCSFileSystem")
    @patch("ssb_parquedit.connection.duckdb.connect")
    def test_token_in_config_skips_fetch(
        self, mock_connect: MagicMock, _mock_gcsf: MagicMock, mock_token: MagicMock
    ) -> None:
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn
        DuckDBConnection({**DB_CONFIG, "token": "given"})
        mock_token.assert_not_called()
        assert any("TOKEN 'given'" in c for c in _sql_calls(mock_conn))


class TestDuckDBGCSFileSystem:
    """gcsfs' default "adaptive" cache leaks prefetch tasks when used by DuckDB."""

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [({}, "none"), ({"cache_type": "readahead"}, "readahead")],
    )
    def test_open_cache_type(self, kwargs: dict[str, str], expected: str) -> None:
        fs = DuckDBGCSFileSystem(token="anon", skip_instance_cache=True)
        with patch.object(DuckDBGCSFileSystem.__bases__[0], "_open") as parent_open:
            fs._open("gs://bucket/key.parquet", "rb", **kwargs)
        assert parent_open.call_args.kwargs["cache_type"] == expected
