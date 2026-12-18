"""Maintenance operations for Ducklake tables."""

import datetime
import logging
import os
import re
import shutil
import tempfile
from typing import Any

import gcsfs

from .maintenance import MaintenanceOperations
from .query import QueryOperations

logger = logging.getLogger(__name__)

_INLINED_DATA_TABLE = re.compile(r"ducklake_inlined_data_(\d+)_\d+")


class CatalogExportImport:
    """Catalog Export and Import.

    This class handles:
    - Exporting catalog
    """

    def __init__(self, connection: Any, db_config: dict[str, str]) -> None:
        """Initialize with a DuckDB connection.

        Args:
            connection: DuckDBConnection instance.
            db_config: Database configuration dict. Required key: catalog_name.
        """
        self.conn = connection
        self.db_config: dict[str, str] | None = db_config

    def export_catalog(self, export_path: str | None = None) -> str:
        """Export the DuckLake metadata catalog to GCS as a DuckDB backup file.

        Flushes and merges inlined data for every table in the catalog, then
        copies all tables from the catalog schema on the kvekk (Quack) server
        into a local DuckDB file, which is uploaded to GCS.

        Args:
            export_path: GCS path (without filename) to upload the backup to.
                Defaults to ``"{data_path}/catalog-export"`` when not given.

        Returns:
            The full GCS path (including filename) of the exported backup file.

        Raises:
            RuntimeError: If ``db_config`` is not initialized.
            Exception: If the export fails, the transaction is rolled back and
                the original exception is re-raised.
        """
        if self.db_config is None:
            raise RuntimeError("db_config is not initialized")

        if export_path is None:
            export_path = f"{self.db_config['data_path']}/catalog-export"

        logger.info("Starting catalog export to '%s'", export_path)

        query = QueryOperations(self.conn, self.db_config)
        maintenance = MaintenanceOperations(self.conn, self.db_config)
        user_tables = query.list_tables()

        for table in user_tables:
            maintenance.flush_inlined_table(table)
            maintenance.merge_adjacent_files(table)

        schema = f"{self.db_config['metadata_schema']}"
        host = self.db_config["host"]
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_file_name = f"{timestamp}_{schema}.duckdb"
        remote_path = f"{export_path}/{backup_file_name}"

        with tempfile.TemporaryDirectory() as tmp_dir:
            backup_file = os.path.join(tmp_dir, backup_file_name)

            try:
                self.conn.sql("BEGIN")

                # Quack does not support READ_ONLY attaches.
                self.conn.sql(
                    f"ATTACH 'quack:{host}' AS catalog_db (DISABLE_SSL TRUE);"
                )
                self.conn.sql(f"ATTACH 'duckdb:{backup_file}' AS backup;")

                self.conn.sql(f"CREATE SCHEMA IF NOT EXISTS backup.{schema};")

                meta_db_tables = self.conn.sql(f"""
                    SELECT table_name
                    FROM duckdb_tables()
                    WHERE database_name = 'catalog_db'
                    AND schema_name = '{schema}'
                """).fetchall()

                for (table_name,) in meta_db_tables:
                    logger.debug("Copying %s.%s ...", schema, table_name)
                    self.conn.sql(f"""
                        CREATE OR REPLACE TABLE backup.{schema}.{table_name} AS
                        SELECT * FROM catalog_db.{schema}.{table_name}
                    """)
                logger.info(
                    "Catalog backup complete: %d table(s) copied", len(meta_db_tables)
                )

                self.conn.sql("COMMIT")

                self.conn.sql("DETACH catalog_db;")
                self.conn.sql("DETACH backup;")

                fs = gcsfs.GCSFileSystem()
                fs.put(backup_file, remote_path)

                logger.info(
                    "Exported catalog to '%s/catalog-export/%s'",
                    remote_path,
                    backup_file_name,
                )

            except Exception:
                try:
                    self.conn.sql("ROLLBACK")
                except Exception:
                    pass  # transaction already rolled back by DuckDB
                raise

        return remote_path

    def import_catalog(self, backup_file_path: str) -> None:
        """Import the DuckLake metadata catalog from a DuckDB backup file.

        Downloads the backup to a temporary file and, if its DuckLake version
        differs from the catalog on the kvekk (Quack) server, migrates the
        copy first (e.g. a 1.0 backup from the old PostgreSQL catalog into a
        1.1 catalog). The metadata schema on the server is then made to
        mirror the backup: rows of shared tables are replaced, tables only in
        the backup (such as inlined data tables) are created, and tables only
        on the server are dropped.

        Reconnect after importing, since the current connection caches the
        catalog state from before the import.

        Args:
            backup_file_path: GCS or local path to the DuckDB backup file to
                restore from (as produced by ``export_catalog``).

        Raises:
            RuntimeError: If ``db_config`` is not initialized, or the backup's
                DuckLake version cannot be migrated to the catalog's version.
            Exception: If the import fails, the transaction is rolled back and
                the original exception is re-raised.
        """
        if self.db_config is None:
            raise RuntimeError("db_config is not initialized")

        schema = f"{self.db_config['metadata_schema']}"
        host = self.db_config["host"]

        logger.info("Starting catalog import from '%s'", backup_file_path)

        with tempfile.TemporaryDirectory() as tmp_dir:
            local_backup = os.path.join(tmp_dir, "backup.duckdb")
            self._download_backup(backup_file_path, local_backup)

            self.conn.sql(f"ATTACH 'quack:{host}' AS restore_db (DISABLE_SSL TRUE);")
            try:
                self._attach_backup(local_backup, schema)
                self._replace_catalog_tables(schema)
                self.conn.sql("DETACH from_backup;")
            finally:
                self.conn.sql("DETACH restore_db;")

        logger.info("Catalog import complete from '%s'", backup_file_path)

    @staticmethod
    def _download_backup(backup_file_path: str, local_path: str) -> None:
        """Copy the backup file to a local path, so it can be migrated."""
        if backup_file_path.startswith("gs://"):
            gcsfs.GCSFileSystem().get(backup_file_path, local_path)
        else:
            shutil.copyfile(backup_file_path, local_path)

    def _catalog_version(self, database: str, schema: str) -> str | None:
        """Return the DuckLake format version of the metadata in ``database``."""
        rows = self.conn.sql(f"""
            SELECT value FROM {database}.{schema}.ducklake_metadata
            WHERE key = 'version'
        """).fetchall()
        return str(rows[0][0]) if rows else None

    def _attach_backup(self, local_backup: str, schema: str) -> None:
        """Attach the local backup as ``from_backup``, migrated to the catalog's version."""
        self.conn.sql(f"ATTACH 'duckdb:{local_backup}' AS from_backup;")

        target_version = self._catalog_version("restore_db", schema)
        backup_version = self._catalog_version("from_backup", schema)
        if backup_version == target_version:
            return

        logger.info(
            "Migrating backup from DuckLake %s to %s", backup_version, target_version
        )
        self.conn.sql("DETACH from_backup;")
        self.conn.sql(f"""
            ATTACH 'ducklake:{local_backup}' AS backup_migration
            (METADATA_SCHEMA {schema}, AUTOMATIC_MIGRATION TRUE);
        """)
        self.conn.sql("DETACH backup_migration;")
        self.conn.sql(f"ATTACH 'duckdb:{local_backup}' AS from_backup;")

        backup_version = self._catalog_version("from_backup", schema)
        if backup_version != target_version:
            self.conn.sql("DETACH from_backup;")
            msg = (
                f"Cannot import a DuckLake {backup_version} backup into a "
                f"DuckLake {target_version} catalog"
            )
            logger.error(msg)
            raise RuntimeError(msg)

    def _list_tables(self, database: str, schema: str) -> set[str]:
        """Return the names of the tables in ``database.schema``."""
        rows = self.conn.sql(f"""
            SELECT table_name
            FROM duckdb_tables()
            WHERE database_name = '{database}'
            AND schema_name = '{schema}'
        """).fetchall()
        return {table_name for (table_name,) in rows}

    def _inlined_select_list(self, schema: str, table_name: str, table_id: int) -> str:
        """Build the select list for an inlined data table of the backup.

        Backups from the old PostgreSQL catalog store text columns of inlined
        data tables as BLOB, while the catalog declares them ``varchar``, which
        makes DuckLake fail when reading them. Such columns are decoded back
        to VARCHAR.
        """
        text_columns = {
            name
            for (name,) in self.conn.sql(f"""
                SELECT column_name
                FROM from_backup.{schema}.ducklake_column
                WHERE table_id = {table_id} AND lower(column_type) = 'varchar'
            """).fetchall()
        }
        columns = self.conn.sql(f"""
            SELECT column_name, data_type
            FROM duckdb_columns()
            WHERE database_name = 'from_backup'
            AND schema_name = '{schema}'
            AND table_name = '{table_name}'
            ORDER BY column_index
        """).fetchall()
        return ", ".join(
            f'decode("{name}") AS "{name}"'
            if data_type == "BLOB" and name in text_columns
            else f'"{name}"'
            for name, data_type in columns
        )

    def _replace_catalog_tables(self, schema: str) -> None:
        """Make ``restore_db.schema`` mirror ``from_backup.schema`` in one transaction."""
        backup_tables = self._list_tables("from_backup", schema)
        target_tables = self._list_tables("restore_db", schema)

        try:
            self.conn.sql("BEGIN")

            for table_name in sorted(backup_tables):
                logger.debug("Copying %s.%s ...", schema, table_name)
                inlined = _INLINED_DATA_TABLE.fullmatch(table_name)
                if inlined:
                    # Inlined data tables have user-defined columns that can differ
                    # from the backup's even when the name matches, so recreate them.
                    if table_name in target_tables:
                        self.conn.sql(f"DROP TABLE restore_db.{schema}.{table_name}")
                    self.conn.sql(f"""
                        CREATE TABLE restore_db.{schema}.{table_name} AS
                        SELECT {self._inlined_select_list(schema, table_name, int(inlined.group(1)))}
                        FROM from_backup.{schema}.{table_name}
                    """)
                elif table_name in target_tables:
                    self.conn.sql(f"""
                        DELETE FROM restore_db.{schema}.{table_name}
                    """)
                    self.conn.sql(f"""
                        INSERT INTO restore_db.{schema}.{table_name} BY NAME
                        SELECT * FROM from_backup.{schema}.{table_name}
                    """)
                else:
                    self.conn.sql(f"""
                        CREATE TABLE restore_db.{schema}.{table_name} AS
                        SELECT * FROM from_backup.{schema}.{table_name}
                    """)

            for table_name in sorted(target_tables - backup_tables):
                logger.debug("Dropping %s.%s ...", schema, table_name)
                self.conn.sql(f"DROP TABLE restore_db.{schema}.{table_name}")

            self.conn.sql("COMMIT")

        except Exception:
            try:
                self.conn.sql("ROLLBACK")
            except Exception:
                pass  # transaction already rolled back by DuckDB
            raise

        logger.info("Restored %d table(s)", len(backup_tables))
