"""Shared helpers for reading DuckLake table metadata."""

import json
from typing import Any
from typing import cast


def get_table_tag_info(connection: Any, table_name: str) -> dict[str, Any] | None:
    """Return the JSON table-comment metadata, if the table has any."""
    result = connection.execute(
        "SELECT table_comment FROM information_schema.tables WHERE table_name = ?",
        [table_name],
    ).df()

    if result.empty or result["TABLE_COMMENT"].iloc[0] is None:
        return None

    return cast(dict[str, Any], json.loads(str(result["TABLE_COMMENT"].iloc[0])))
