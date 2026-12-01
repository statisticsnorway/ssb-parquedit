"""Tests for shared DuckLake metadata reads."""

from unittest.mock import MagicMock

import pandas as pd

from ssb_parquedit.metadata import get_table_tag_info


def test_get_table_tag_info_decodes_table_comment() -> None:
    connection = MagicMock()
    connection.execute.return_value.df.return_value = pd.DataFrame(
        {"TABLE_COMMENT": ['{"product_name": "cities"}']}
    )

    result = get_table_tag_info(connection, "cities")

    assert result == {"product_name": "cities"}
    connection.execute.assert_called_once_with(
        "SELECT table_comment FROM information_schema.tables WHERE table_name = ?",
        ["cities"],
    )


def test_get_table_tag_info_returns_none_when_comment_is_null() -> None:
    connection = MagicMock()
    connection.execute.return_value.df.return_value = pd.DataFrame(
        {"TABLE_COMMENT": [None]}
    )

    assert get_table_tag_info(connection, "cities") is None


def test_get_table_tag_info_returns_none_when_table_is_missing() -> None:
    connection = MagicMock()
    connection.execute.return_value.df.return_value = pd.DataFrame(
        {"TABLE_COMMENT": []}
    )

    assert get_table_tag_info(connection, "missing_table") is None
