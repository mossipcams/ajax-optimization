from __future__ import annotations

from datetime import datetime
from typing import Any

from homellm_format import home_from_static_context, homellm_training_row
from sayso_contract import area_context, compact_prompt

compact_training_row = homellm_training_row

_AREA_MARKER = "\nArea context:\n"
_DATE_LINE = compact_prompt.current_date_line(datetime(2026, 1, 1, 12, 0))


def _area_from_sayso_system(content: str) -> area_context.AreaContext:
    _, marker, block = content.rpartition(_AREA_MARKER)
    if not marker:
        raise ValueError("sayso row has no Area context block")
    values = dict(line.split(": ", 1) for line in block.split("\n"))
    satellite = values["satellite_area"]
    target = values["target_area"]
    return area_context.AreaContext(
        None if satellite == "none" else satellite,
        None if target == "none" else target,
        values["target_area_source"],
    )


def compact_area_training_row(row: dict[str, Any]) -> dict[str, Any]:
    source = row["messages"][0]["content"]
    compact_row = homellm_training_row(row)
    system = compact_prompt.render_area_system_prompt(
        home_from_static_context(source), _DATE_LINE, _area_from_sayso_system(source)
    )
    messages = compact_row["messages"]
    messages = [{**messages[0], "content": system}, *messages[1:]]
    messages = area_context.tools_before_area_messages(messages, compact_row["tools"])
    return {**compact_row, "messages": messages, "tools": []}
