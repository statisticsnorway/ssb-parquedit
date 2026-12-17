"""ParquEdit - Clean facade for DuckDB table management with DuckLake catalog."""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

from ssb_parquedit.catalogexportimport import CatalogExportImport

from .connection import DuckDBConnection
from .ddl import DDLOperations
from .dml import DMLOperations
from .functions import create_config
from .maintenance import MaintenanceOperations
from .query import QueryOperations

logger = logging.getLogger(__name__)

_DEFAULT_LOCAL_PATH = Path.home() / ".parquedit"


class ParquEdit:
    """A class for managing DuckDB tables with DuckLake catalog integration.

    This facade provides a unified interface to DDL, DML, and Query operations.
    Each method opens and closes its own connection automatically.

    """

    def __init__(self, config: dict[str, str] | None = None) -> None:
        """Initialize ParquEdit with optional database configuration.

        Args:
            config: Optional database configuration dict. If None, configuration
                is auto-detected from the Dapla environment variables.
        """
        self._db_config = config if config is not None else create_config()
        self._conn: DuckDBConnection | None = None

    def _get_connection(self) -> DuckDBConnection:
        """Return cached connection, creating it on first call."""
        if self._conn is None:
            self._conn = DuckDBConnection(self._db_config)

        return self._conn

    def _ddl_operations(self) -> DDLOperations:
        """Create DDL operations bound to this facade's connection and config."""
        return DDLOperations(self._get_connection(), self._db_config)

    def _dml_operations(self) -> DMLOperations:
        """Create DML operations bound to this facade's connection and config."""
        return DMLOperations(self._get_connection(), self._db_config)

    def _query_operations(self) -> QueryOperations:
        """Create query operations bound to this facade's connection and config."""
        return QueryOperations(self._get_connection(), self._db_config)

    def _maintenance_operations(self) -> MaintenanceOperations:
        """Create maintenance operations bound to this facade's connection and config."""
        return MaintenanceOperations(self._get_connection(), self._db_config)

    def _catalog_export_import(self) -> CatalogExportImport:
        """Create catalog backup operations bound to this facade's connection."""
        return CatalogExportImport(self._get_connection(), self._db_config)

    def close(self) -> None:
        """Close the connection explicitly."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "ParquEdit":
        """Open a persistent connection when used as a context manager.

        Returns:
            ParquEdit: This instance with an active connection.
        """
        self._get_connection()
        return self

    def __exit__(self, *args: object) -> None:
        """Close the connection when exiting the context manager."""
        self.close()

    def __del__(self) -> None:
        """Close the connection when the instance is garbage-collected."""
        self.close()

    # ============ Alternative constructors ============

    @classmethod
    def from_connection(
        cls,
        connection: DuckDBConnection,
        db_config: dict[str, str] | None = None,
    ) -> "ParquEdit":
        """Create a ParquEdit instance from an existing connection.

        Useful for testing and advanced use cases where the connection
        is created and configured outside of ParquEdit.

        Args:
            connection: An already established DuckDBConnection.
            db_config: Optional configuration. Defaults to {}.

        Returns:
            ParquEdit: An instance connected to the given connection.
        """
        instance = cls.__new__(cls)
        instance._conn = connection
        instance._db_config = db_config or {}
        return instance

    @classmethod
    def local(cls, path: str | Path = _DEFAULT_LOCAL_PATH) -> "ParquEdit":
        """Create a ParquEdit instance backed by a persistent local SQLite catalog.

        Useful for local development without GCS or PostgreSQL access.
        The catalog and data files are stored at ``path`` and persist across
        sessions. The directory is created if it does not already exist.

        Args:
            path: Directory for the SQLite catalog and Parquet data files.
                Defaults to ``~/.parquedit``.

        Returns:
            ParquEdit: An instance backed by a local SQLite DuckLake catalog.

        Example:
            >>> # doctest: +SKIP
            >>> pe = ParquEdit.local()                       # uses ~/.parquedit
            >>> pe = ParquEdit.local("/tmp/my_dev_catalog")  # custom path
            >>> pe.create_table("cities", source=df, product_name="dev")
            >>> pe.close()
        """
        from .local import LocalDuckDBConnection

        data_path = Path(path)
        data_path.mkdir(parents=True, exist_ok=True)
        conn = LocalDuckDBConnection(data_path=str(data_path))
        return cls.from_connection(
            conn,
            db_config={
                # Keep this alias in sync with LocalDuckDBConnection ATTACH AS name.
                "catalog_name": "test_catalog",
                "metadata_schema": "main",
                "data_path": "",
            },
        )

    @classmethod
    def local_with_gcs_data(
        cls,
        catalog_path: str | Path,
        catalog_name: str = "restored_catalog",
    ) -> "ParquEdit":
        """Create a ParquEdit instance from a local DuckDB catalog file with GCS-hosted data.

        Useful for inspecting or restoring from a DuckLake catalog export/backup
        (a ``.duckdb`` file) while the actual Parquet data lives on GCS.

        Args:
            catalog_path: Path to the local DuckDB catalog file
                (e.g. an exported/backed-up ``.duckdb`` catalog).

            catalog_name: Name to attach the catalog under.
                Defaults to ``"restored_catalog"``.


        Returns:
            ParquEdit: An instance backed by the local catalog and GCS data.

        Example:
            >>> # doctest: +SKIP
            >>> pe = ParquEdit.from_local_catalog_gcs_data(
            ...     "localcopy.duckdb",
            ... )
            >>> pe.view("some_table")
            >>> pe.close()
        """
        from .local_backup import LocalCatalogGCSDataConnection

        assert catalog_name is not None

        conn = LocalCatalogGCSDataConnection(
            catalog_path=str(catalog_path),
            catalog_name=catalog_name,
        )
        return cls.from_connection(
            conn,
            db_config={
                "catalog_name": catalog_name,
            },
        )

    # ============ DDL Operations ============

    def create_table(
        self,
        table_name: str,
        source: pd.DataFrame | pl.DataFrame | dict[str, Any] | str,
        product_name: str | None = None,
        user_defined_id: list[str] | None = None,
        part_columns: list[str] | None = None,
        fill: bool = False,
        inlining_row_limit: int | None = None,
    ) -> None:
        """Create a new table in the DuckLake catalog.

        Args:
            table_name: Name of the table to create. Must be lowercase, start
                with a letter or underscore, and contain only lowercase letters,
                numbers, and underscores. Maximum 20 characters.
            source: Source for the table schema. Can be:
                - pd.DataFrame: Creates table structure from the DataFrame schema.
                - pl.DataFrame: Creates table structure from the DataFrame schema.
                - dict: JSON Schema specification defining the table structure.
                - str: GCS path (gs://) to a Parquet file to infer schema from.
            product_name: Label identifying the product this table belongs to.
                Stored as a comment on the table. Must not be None or empty.
            user_defined_id: A list of columns that together uniquely identify a row,
                used to mimic a primary key. Defaults to None.
            part_columns: Optional list of column names to partition the table by.
            fill: If True, inserts data from source into the table immediately
                after creation. Defaults to False.
            inlining_row_limit: Maximum number of rows per insert that are stored
                in the metadata catalog instead of as Parquet files, for this
                table only. ``0`` disables inlining. Defaults to None, which uses
                the connection default (300).

        Raises:
            ValueError: If product_name is None or empty, or inlining_row_limit
                is not a non-negative integer.
        """
        if not product_name:
            msg = "'product_name' must have a value, please provide the valid product-name for your table"
            logger.error(msg)
            raise ValueError(msg)

        if not user_defined_id:
            msg = "'user_defined_id' must have at least one element, please provide a combination of columns for your table"
            logger.error(msg)
            raise ValueError(msg)

        if inlining_row_limit is not None:
            DDLOperations.validate_inlining_row_limit(inlining_row_limit)

        ddl = self._ddl_operations()
        dml = self._dml_operations()

        ddl.create_table(table_name, source, part_columns)

        if inlining_row_limit is not None:
            ddl.set_inlining_row_limit(table_name, inlining_row_limit)

        if fill:
            dml.insert_data(table_name, source)

        tag_info = json.dumps(
            {
                "product_name": product_name,
                "user_defined_id": user_defined_id,
            }
        )

        self._get_connection().execute(
            f"COMMENT ON TABLE {table_name} IS '{tag_info}';"
        )

    def drop_table(self, table_name: str, cleanup: bool = False) -> None:
        """Drop a table from the DuckLake catalog.

        By default, only removes the table from the catalog. DuckLake preserves
        data files and snapshot history, so edit history remains accessible via
        get_edits() after a normal drop.

        When cleanup=True, additionally expires snapshots and deletes GCS data files.
        This permanently destroys all history and cannot be undone.

        Args:
            table_name: Name of the table to drop.
            cleanup: If True, expire snapshots and delete GCS data files.
                Defaults to False. History is permanently lost when True.

        Example:
            >>> # doctest: +SKIP
            >>> con = ParquEdit()
            >>> con.drop_table("my_table")             # History preserved
            >>> con.drop_table("my_table", cleanup=True) # Full deletion, history lost
        """
        self._ddl_operations().drop_table(table_name, cleanup=cleanup)

    def set_inlining_row_limit(self, table_name: str, limit: int | None) -> None:
        """Set or reset the data inlining row limit for a single table.

        Inserts with at most ``limit`` rows are stored in the metadata catalog
        instead of as new Parquet files. The setting is stored in the catalog,
        so it applies to all users, and overrides the connection default (300).

        Args:
            table_name: Name of the table.
            limit: Maximum number of rows to inline per insert. ``0`` disables
                inlining for the table. ``None`` removes the override so the
                connection default applies again.

        Example:
            >>> # doctest: +SKIP
            >>> con = ParquEdit()
            >>> con.set_inlining_row_limit("big_table", 0)       # Always Parquet
            >>> con.set_inlining_row_limit("small_edits", 5000)  # Inline more
            >>> con.set_inlining_row_limit("small_edits", None)  # Back to default
        """
        conn = self._get_connection()
        ddl = DDLOperations(conn, self._db_config)
        ddl.set_inlining_row_limit(table_name, limit)

    # ============ DML Operations ============

    def insert_data(
        self, table_name: str, source: pd.DataFrame | pl.DataFrame | str
    ) -> None:
        """Insert data into a table.

        Args:
            table_name: The name of the table to insert data into.
            source: The data to insert. Can be a pandas or polars DataFrame, or a
                string file path to a data file.
        """
        self._dml_operations().insert_data(table_name, source)

    # ============ Query Operations ============

    def view(
        self,
        table_name: str,
        where: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        columns: list[str] | None = None,
        order_by: str | None = None,
        output_format: str = "pandas",
    ) -> Any:
        """View the contents of a table.

        Args:
            table_name: The name of the table to query.
            where: Optional raw SQL WHERE clause to filter results. String values
                must use single quotes, e.g. "name = 'Alice'"; double quotes
                denote identifiers. Defaults to None.
            limit: Maximum number of rows to return. Defaults to None.
            offset: Number of rows to skip before returning results. Defaults to 0.
            columns: List of column names to include. Defaults to None, which returns all columns.
            order_by: Column name to sort results by. Defaults to None.
            output_format: Format of the returned data. Defaults to 'pandas'.

        Returns:
            Any: Query results in the specified output format.
        """
        return self._query_operations().view(
            table_name,
            where=where,
            limit=limit,
            offset=offset,
            columns=columns,
            order_by=order_by,
            output_format=output_format,
        )

    def time_travel(
        self,
        table_name: str,
        at_time: str,
        where: str | None = None,
        limit: int | None = None,
        offset: int = 0,
        columns: list[str] | None = None,
        order_by: str | None = None,
        output_format: str = "pandas",
    ) -> Any:
        """View the contents of a table as it existed at a specific point in time.

        Args:
            table_name: The name of the table to query.
            at_time: Timestamp identifying the snapshot to query, formatted as
                "YYYY-MM-DD HH:MM:SS" (e.g. "2026-09-26 00:00:00").
            where: Optional raw SQL WHERE clause to filter results. String values
                must use single quotes, e.g. "name = 'Alice'"; double quotes
                denote identifiers. Defaults to None.
            limit: Maximum number of rows to return. Defaults to None.
            offset: Number of rows to skip before returning results. Defaults to 0.
            columns: List of column names to include. Defaults to None, which returns all columns.
            order_by: Column name to sort results by. Defaults to None.
            output_format: Format of the returned data. Defaults to 'pandas'.

        Returns:
            Any: Query results in the specified output format, as of the given time.
        """
        return self._query_operations().time_travel(
            table_name,
            at_time,
            where=where,
            limit=limit,
            offset=offset,
            columns=columns,
            order_by=order_by,
            output_format=output_format,
        )

    def count(
        self,
        table_name: str,
        where: str | None = None,
    ) -> int:
        """Count the number of rows in a table.

        Args:
            table_name: The name of the table to count rows in.
            where: Optional SQL WHERE clause to filter results. Defaults to None.

        Returns:
            int: The number of rows in the table.
        """
        return self._query_operations().count(table_name, where)

    def exists(self, table_name: str) -> bool:
        """Check if a table exists in the database.

        Args:
            table_name: The name of the table to check for existence.

        Returns:
            bool: True if the table exists, False otherwise.
        """
        return self._query_operations().table_exists(table_name)

    def list_tables(self) -> list[str]:
        """List all tables in the current catalog.

        Returns:
            list[str]: A list of table names in the catalog, sorted alphabetically.
        """
        return self._query_operations().list_tables()

    def edit(
        self,
        table_name: str,
        rowid: int,
        changes: dict[str, Any],
        change_event_reason: str,
        change_comment: str,
    ) -> None:
        """Edit a single row in a table by its row ID.

        Args:
            table_name: The name of the table to edit.
            rowid: The ID of the row to update.
            changes: A dictionary mapping column names to their new values.
            change_event_reason: A short reason code describing the type of change event.
            change_comment: A human-readable comment describing the change.
        """
        self._dml_operations().edit(
            table_name, rowid, changes, change_event_reason, change_comment
        )

    def update_where(
        self,
        table_name: str,
        where: str,
        changes: dict[str, Any],
        change_event_reason: str,
        change_comment: str,
    ) -> None:
        """Edit rows in a table matching a WHERE clause.

        Args:
            table_name: The name of the table to edit.
            where: SQL WHERE clause (without the WHERE keyword) selecting the
                rows to update, e.g. "population < 100000" or "id IN (1, 2)".
            changes: A dictionary mapping column names to their new values.
            change_event_reason: A short reason code describing the type of change event.
            change_comment: A human-readable comment describing the change.
        """
        self._dml_operations().update_where(
            table_name, where, changes, change_event_reason, change_comment
        )

    def update_bulk(
        self,
        table_name: str,
        changes: dict[int, dict[str, Any]],
        change_event_reason: str,
        change_comment: str,
        script_id: str,
        script_info: str,
    ) -> None:
        """Edit multiple rows in a table by their row IDs.

        Args:
            table_name: The name of the table to edit.
            changes: A dictionary mapping row IDs to dictionaries of column names and their new values.
            change_event_reason: A short reason code describing the type of change event.
            change_comment: A human-readable comment describing the change.
            script_id: The ID of the script making the updates.
            script_info: Additional information about the script. Eg function parameters
        """
        self._dml_operations().update_bulk(
            table_name,
            changes,
            change_event_reason,
            change_comment,
            script_id,
            script_info,
        )

    def delete_row(
        self,
        table_name: str,
        where: str,
        change_event_reason: str,
        change_comment: str,
    ) -> None:
        """Delete one or more rows from a table matching a WHERE clause.

        Selects the rows to delete using the same ``where`` filter syntax as
        ``view()``, then deletes all matching rows in a single ``DELETE``
        statement. The whole batch is logged as a single edit in the DuckLake
        snapshot's commit metadata — recording the number of rows deleted and
        each row's ``user_defined_id``/full column values as lists — rather
        than one edit per deleted row.

        Args:
            table_name: The name of the table to delete rows from.
            where: SQL WHERE clause (without the WHERE keyword) selecting the
                rows to delete, e.g. "population < 100000" or "id IN (1, 2)".
            change_event_reason: A short reason code describing the type of change event.
            change_comment: A human-readable comment describing the change.
        """
        self._dml_operations().delete_row(
            table_name, where, change_event_reason, change_comment
        )

    def get_edits(self, table_name: str | None = None) -> pd.DataFrame:
        """Retrieve changelog entries from DuckLake snapshots.

        Fetches all snapshots with non-null commit metadata, parses the JSON
        payload in 'commit_extra_info' into separate columns, and optionally
        filters by table name.

        Args:
            table_name: If provided, only returns edits for the given table.
                If None, returns edits for all tables.

        Returns:
            A DataFrame with snapshot data and parsed changelog columns,
            including change_event_reason, changed_by, user_defined_id,
            old_values, new_values, and more.
        """
        return self._query_operations().get_edits(table_name)

    # ============ Maintenance Operations ============

    def flush_inlined_table(self, table_name: str) -> None:
        """Flush a table's inlined data to Parquet storage.

        Materializes any inlined inserts and deletes for the given table from the
        metadata catalog into Parquet files. Tables with no inlined data are left
        untouched.

        Args:
            table_name: Name of the table to flush.

        """
        self._maintenance_operations().flush_inlined_table(table_name)

    def merge_adjacent_files(self, table_name: str) -> None:
        """Compact a table's small Parquet files into fewer, larger ones.

        Merges the adjacent Parquet files for the given table without expiring
        snapshots, preserving time travel and the data change feed. Old files are
        not deleted by this call; run a cleanup afterwards to remove them.

        Args:
            table_name: Name of the table to compact.

        """
        self._maintenance_operations().merge_adjacent_files(table_name)

    # ============ Export Catalog Operations ============

    def export_catalog(self, export_path: str | None = None) -> str:
        """Export the DuckLake metadata catalog to GCS as a DuckDB backup file.

        Args:
            export_path: GCS path (without filename) to upload the backup to.
                Defaults to ``"{data_path}/catalog-export"`` when not given.

        Returns:
            The full GCS path (including filename) of the exported backup file.
        """
        return self._catalog_export_import().export_catalog(export_path)

    # ============ Import Catalog Operations ============

    def import_catalog(self, backup_file_path: str) -> None:
        """Import a DuckDB backup file from GCS to the metadata catalog on the kvekk server.

        Args:
            backup_file_path: GCS path (with filename) to the backup-file to be imported
        """
        self._catalog_export_import().import_catalog(backup_file_path)
