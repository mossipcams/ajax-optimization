from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)
from training_paths import configure

configure()

from sayso_contract import compact_prompt

from homellm_format import home_from_static_context

AREA_CONTEXT_MARKER = "Area context:"
_AREA_CONTEXT_PREFIXES = ("satellite_area:", "target_area:", "target_area_source:")


def extract_area_context_text(content: str) -> str:
    lines = content.splitlines()
    starts = [index for index, line in enumerate(lines) if line.strip() == AREA_CONTEXT_MARKER]
    if not starts:
        raise ValueError(
            "canonical row system message has no 'Area context:' block; compact "
            "format requires the verbatim four-line area block"
        )
    block = lines[starts[-1] : starts[-1] + 4]
    if len(block) != 4 or any(
        not line.startswith(prefix) for line, prefix in zip(block[1:], _AREA_CONTEXT_PREFIXES)
    ):
        raise ValueError(
            "canonical row 'Area context:' block is malformed; expected four lines: "
            "Area context:/satellite_area/target_area/target_area_source"
        )
    return "\n".join(block)


def compact_training_row(row: dict[str, Any]) -> dict[str, Any]:
    messages = row.get("messages") or []
    content = (messages[0].get("content") or "") if messages else ""
    devices = home_from_static_context(content)["entities"]
    area_context_text = extract_area_context_text(content)
    converted = [
        {**messages[0], "content": compact_prompt.render_system_prompt(devices, area_context_text)}
    ]
    tools = row.get("tools") or []
    for message in messages[1:]:
        message = dict(message)
        calls = message.get("tool_calls")
        if calls:
            message["tool_calls"] = [
                {
                    **call,
                    "function": {
                        **call["function"],
                        "name": compact_prompt.plain_name(call["function"]["name"]),
                    },
                }
                for call in calls
            ]
        if message.get("role") == "tool" and isinstance(message.get("content"), str):
            message["content"] = compact_prompt.strip_tool_namespaces(message["content"], tools)
        converted.append(message)
    return {**row, "messages": converted, "tools": compact_prompt.plain_tool_specs(tools)}