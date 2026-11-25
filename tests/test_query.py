import unittest
from datetime import datetime
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from ssb_parquedit.connection import DuckDBConnection
from ssb_parquedit.parquedit import ParquEdit
from ssb_parquedit.query import QueryOperations


class TestView(unittest.TestCase):
    def setUp(self) -> None:
        self.conn: DuckDBConnection = MagicMock()
        self.db_config: dict[str, str] = MagicMock()

        self.conn.sql.return_value.df.return_value = "pandas"
        self.conn.sql.return_value.pl.return_value = "polars"
        self.conn.sql.return_value.to_arrow_table.return_value = "pyarrow"

        self.qo = QueryOperations(self.conn, self.db_config)

    def test_invalid_output_format(self) -> None:
        table_name = "test_table"
        output_format = "INVALID"
        with self.assertRaises(ValueError) as cm:
            self.qo.view(table_name, output_format=output_format)
        e = cm.exception
        self.assertEqual(
            e.args[0],
            f"Unknown output_format: {output_format}. Must be 'pandas', 'polars', or 'pyarrow'.",
        )

    def test_output_format_pandas(self) -> None:
        table_name = "test_table"
        output_format = "pandas"
        result = self.qo.view(table_name, output_format=output_format)
        self.assertEqual(result, "pandas")

    def test_output_format_polars(self) -> None:
        table_name = "test_table"
        output_format = "polars"
        result = self.qo.view(table_name, output_format=output_format)
        self.assertEqual(result, "polars")

    def test_output_format_pyarrow(self) -> None:
        table_name = "test_table"
        output_format = "pyarrow"
        result = self.qo.view(table_name, output_format=output_format)
        self.assertEqual(result, "pyarrow")

    def test_builds_current_table_query_with_shared_options(self) -> None:
        self.qo.view(
            "test_table",
            where="id > 1",
            limit=3,
            offset=2,
            columns=["id", "name"],
            order_by="id DESC",
        )

        self.conn.execute.assert_called_once_with(  # type: ignore
            "SELECT rowid, id, name FROM test_table WHERE id > 1 "
            "ORDER BY id DESC LIMIT 3 OFFSET 2"
        )


class TestTimeTravel(unittest.TestCase):
    def setUp(self) -> None:
        self.conn: DuckDBConnection = MagicMock()
        self.db_config: dict[str, str] = MagicMock()

        self.conn.sql.return_value.df.return_value = "pandas"
        self.conn.sql.return_value.pl.return_value = "polars"
        self.conn.sql.return_value.to_arrow_table.return_value = "pyarrow"

        self.qo = QueryOperations(self.conn, self.db_config)

    def test_invalid_output_format(self) -> None:
        table_name = "test_table"
        output_format = "INVALID"
        at_time = "2024-01-01"
        with self.assertRaises(ValueError) as cm:
            self.qo.time_travel(
                table_name, at_time=at_time, output_format=output_format
            )
        e = cm.exception
        self.assertEqual(
            e.args[0],
            f"Unknown output_format: {output_format}. Must be 'pandas', 'polars', or 'pyarrow'.",
        )

    def test_columns_is_set(self) -> None:
        ex = MagicMock()
        self.conn.sql = ex  # type: ignore
        table_name = "test_table"
        at_time = "2024-01-01"
        columns = ["id", "name"]
        self.qo.time_travel(table_name, at_time=at_time, columns=columns)
        ex_call_args = [c.args[0] for c in ex.call_args_list]
        self.assertIn("rowid, " + ", ".join(columns), ex_call_args[0])

    def test_binds_timestamp_and_shared_query_options(self) -> None:
        at_time = "2024-01-01 12:00:00"

        self.qo.time_travel(
            "test_table",
            at_time=at_time,
            where="id > 1",
            limit=3,
            offset=2,
            columns=["id", "name"],
            order_by="id DESC",
        )

        self.conn.execute.assert_called_once_with(  # type: ignore
            "SELECT rowid, id, name FROM test_table AT (TIMESTAMP => ?) "
            "WHERE id > 1 ORDER BY id DESC LIMIT 3 OFFSET 2",
            [at_time],
        )

    def test_order_by_is_set(self) -> None:
        ex = MagicMock()
        self.conn.sql = ex  # type: ignore
        table_name = "test_table"
        at_time = "2024-01-01"
        order_by = "id"
        self.qo.time_travel(table_name, at_time=at_time, order_by=order_by)
        ex_call_args = [c.args[0] for c in ex.call_args_list]
        self.assertIn("ORDER BY id", ex_call_args[0])

    def test_offset_is_set(self) -> None:
        ex = MagicMock()
        self.conn.sql = ex  # type: ignore
        table_name = "test_table"
        at_time = "2024-01-01"
        offset = 10
        self.qo.time_travel(table_name, at_time=at_time, offset=offset)
        ex_call_args = [c.args[0] for c in ex.call_args_list]
        self.assertIn("OFFSET 10", ex_call_args[0])

    def test_output_format_is_pandas(self) -> None:
        table_name = "test_table"
        output_format = "pandas"
        at_time = "2024-01-01"
        result = self.qo.time_travel(
            table_name, at_time=at_time, output_format=output_format
        )
        self.assertEqual(result, "pandas")

    def test_output_format_is_polars(self) -> None:
        table_name = "test_table"
        output_format = "polars"
        at_time = "2024-01-01"
        result = self.qo.time_travel(
            table_name, at_time=at_time, output_format=output_format
        )
        self.assertEqual(result, "polars")

    def test_output_format_is_pyarrow(self) -> None:
        table_name = "test_table"
        output_format = "pyarrow"
        at_time = "2024-01-01"
        result = self.qo.time_travel(
            table_name, at_time=at_time, output_format=output_format
        )
        self.assertEqual(result, "pyarrow")


@pytest.mark.parametrize(
    ("output_format", "expected_type"),
    [("pandas", pd.DataFrame), ("polars", pl.DataFrame), ("pyarrow", pa.Table)],
)
def test_output_formats_on_real_connection(
    pe: ParquEdit, output_format: str, expected_type: type[Any]
) -> None:
    df = pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
    pe.create_table(
        "fmt_table", df, product_name="test", user_defined_id=["id"], fill=True
    )
    at_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    viewed = pe.view("fmt_table", output_format=output_format)
    travelled = pe.time_travel(
        "fmt_table", at_time=at_time, output_format=output_format
    )

    for result in (viewed, travelled):
        assert isinstance(result, expected_type)
        assert len(result) == 3
