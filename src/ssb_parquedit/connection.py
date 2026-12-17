"""DuckDB connection management with DuckLake catalog support."""

import logging
from typing import Any

import duckdb
import duckdb_core_ext_ducklake
import gcsfs

from .functions import get_kvekk_token

logger = logging.getLogger(__name__)

_CLOSED_MSG = "Connection is closed."


class DuckDBGCSFileSystem(gcsfs.GCSFileSystem):  # type: ignore[misc]
    """GCS filesystem tuned for registration with DuckDB.

    DuckDB opens files through ``fs.open(path, mode)`` and issues its own
    large range reads (Parquet footers and column chunks), so extra caching in
    fsspec only adds bytes. Since gcsfs 2026 the default ``cache_type`` is
    ``"adaptive"``, which starts a background prefetch task per opened file.
    These tasks speculatively download data DuckDB never asks for and are
    often left pending when DuckDB closes the file, producing
    ``Task was destroyed but it is pending!`` warnings. Defaulting to
    ``cache_type="none"`` avoids both.
    """

    def _open(self, path: str, mode: str = "rb", **kwargs: Any) -> Any:
        kwargs.setdefault("cache_type", "none")
        return super()._open(path, mode, **kwargs)


def connect(extensions: tuple[str, ...] = ()) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection and load extensions installed from PyPI.

    Extensions come from the ``duckdb-core-ext-*`` packages, which place their
    binaries in ``site-packages/.duckdb_extensions``. The ``duckdb`` Python
    module does not search that directory by itself, so it is passed in via
    ``extension_directories``. Extensions are loaded explicitly, since
    autoloading only checks the first directory and would otherwise try to
    download them.

    Args:
        extensions: Extension names to load, e.g. ``("ducklake", "quack")``.

    Returns:
        A DuckDB connection with the given extensions loaded.
    """
    conn = duckdb.connect(
        config={
            "extension_directories": [duckdb_core_ext_ducklake.get_extensions_dir()]
        }
    )
    for ext in extensions:
        conn.sql(f"LOAD {ext}")
    return conn


class DuckDBConnection:
    """Manages DuckDB connection with DuckLake catalog integration.

    Handles connection lifecycle, GCS filesystem registration, DuckLake
    and Quack extension loading, and catalog attachment.

    Example:
        >>> # doctest: +SKIP
        >>> config = {
        ...     "host": "dapla-ffunk.kvekk.svc.cluster.local",
        ...     "catalog_name": "my_catalog",
        ...     "data_path": "gs://bucket/path",
        ...     "metadata_schema": "ducklake",
        ... }
        >>> conn = DuckDBConnection(config)
        >>> conn.execute("SELECT 1")
        >>> conn.close()
    """

    _conn: duckdb.DuckDBPyConnection | None = None
    _catalog_name: str | None = None

    def __init__(self, db_config: dict[str, str]) -> None:
        """Initialize DuckDB connection with DuckLake catalog.

        Creates a new DuckDB connection, loads the required extensions,
        registers the GCS filesystem, stores the kvekk token in a Quack
        secret, and attaches the DuckLake catalog whose metadata is hosted
        on the team's kvekk (Quack) server.

        Args:
            db_config: Database configuration dict with the following keys:

                - ``host``: Hostname of the kvekk (Quack) server.
                - ``catalog_name``: Name of the DuckLake catalog to attach.
                - ``data_path``: GCS path for data storage (e.g. ``gs://bucket/path``).
                - ``metadata_schema``: Schema on the server for DuckLake metadata.
                - ``token`` (optional): Token for the kvekk server. Fetched
                  with ``dapla_auth_client`` when not given.

        """
        token = db_config.get("token") or get_kvekk_token()
        host = db_config["host"]

        self._conn = connect(("httpfs", "ducklake", "quack"))

        self._conn.register_filesystem(DuckDBGCSFileSystem())

        # The secret is scoped to the server, so later ATTACHes of
        # 'quack:{host}' (e.g. catalog export/import) authenticate too.
        escaped_token = token.replace("'", "''")
        self._conn.sql(
            f"CREATE SECRET kvekk (TYPE quack, TOKEN '{escaped_token}', "
            f"SCOPE 'quack:{host}')"
        )

        # kvekk is only reachable inside the cluster and serves plain HTTP.
        self._conn.sql(f"""
            ATTACH 'ducklake:quack:{host}' AS {db_config["catalog_name"]}
            (DATA_PATH '{db_config["data_path"]}',
            METADATA_SCHEMA {db_config["metadata_schema"]},
            DATA_INLINING_ROW_LIMIT 300,
            META_DISABLE_SSL TRUE);
            """)
        self._conn.sql(f"USE {db_config['catalog_name']}")

        self._catalog_name = db_config["catalog_name"]
        logger.info(
            "Connected to DuckLake catalog '%s' (data_path=%s)",
            db_config["catalog_name"],
            db_config["data_path"],
        )

    def execute(self, sql: str, parameters: list[Any] | None = None) -> Any:
        """Execute a SQL statement.

        Args:
            sql: SQL statement to execute.
            parameters: Optional list of parameters for parameterized queries.

        Returns:
            DuckDB relation containing the query results.

        Raises:
            RuntimeError: If the connection has been closed.

        Example:
            >>> # doctest: +SKIP
            >>> conn.execute("SELECT count(*) FROM my_table")
            >>> conn.execute("SELECT * FROM my_table WHERE id = ?", [42])
        """
        if self._conn is None:
            logger.error(_CLOSED_MSG)
            raise RuntimeError(_CLOSED_MSG)
        if parameters is not None:
            return self._conn.execute(sql, parameters)
        return self._conn.execute(sql)

    def sql(self, query: str, parameters: list[Any] | None = None) -> Any:
        """Execute a SQL query.

        Equivalent to ``execute`` but uses DuckDB's ``sql`` method, which
        accepts a broader range of statement types including multi-statement
        strings and DuckDB-specific syntax.

        Args:
            query: SQL query to execute.
            parameters: Optional list of parameters for parameterized queries.

        Returns:
            DuckDB relation containing the query results.

        Raises:
            RuntimeError: If the connection has been closed.

        Example:
            >>> # doctest: +SKIP
            >>> conn.sql("CALL ducklake_flush_inlined_data('my_catalog')")
        """
        if self._conn is None:
            logger.error(_CLOSED_MSG)
            raise RuntimeError(_CLOSED_MSG)
        if parameters is not None:
            return self._conn.sql(query, params=parameters)
        return self._conn.sql(query)

    def register(self, name: str, obj: Any) -> None:
        """Register a Python object as a virtual table in DuckDB.

        Makes a Python object (typically a DataFrame) queryable as a SQL
        table within the current connection.

        Args:
            name: Name to assign to the virtual table.
            obj: Python object to register, typically a ``pd.DataFrame``
                or ``pyarrow.Table``.

        Raises:
            RuntimeError: If the connection has been closed.

        Example:
            >>> # doctest: +SKIP
            >>> conn.register("staging", df)
            >>> conn.execute("INSERT INTO my_table SELECT * FROM staging")
        """
        if self._conn is None:
            logger.error(_CLOSED_MSG)
            raise RuntimeError(_CLOSED_MSG)
        self._conn.register(name, obj)

    def close(self) -> None:
        """Close the underlying DuckDB connection.

        After calling this method, any further calls to ``execute``, ``sql``,
        ``register``, or ``raw`` will raise a ``RuntimeError``.

        Example:
            >>> # doctest: +SKIP
            >>> conn.close()
        """
        if self._conn is not None:
            self._conn.close()
            self._conn = None
            logger.info(
                "Closed connection to DuckLake catalog '%s'", self._catalog_name
            )

    @property
    def raw(self) -> duckdb.DuckDBPyConnection:
        """The underlying DuckDB connection instance.

        Provides direct access to the raw ``duckdb.DuckDBPyConnection`` for
        use with external libraries such as Ibis that require a native DuckDB
        connection object.

        Returns:
            The underlying ``duckdb.DuckDBPyConnection`` instance.

        Raises:
            RuntimeError: If the connection has been closed.

        Example:
            >>> # doctest: +SKIP
            >>> import ibis
            >>> ibis_conn = ibis.duckdb.connect(conn=ducklake_conn.raw)
        """
        if self._conn is None:
            logger.error(_CLOSED_MSG)
            raise RuntimeError(_CLOSED_MSG)
        return self._conn
