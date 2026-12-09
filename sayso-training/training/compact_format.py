from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)
from training_paths import configure

configure()

from sayso_contract import compact_prompt

from homellm_format import home_from_static_context

def compact_training_row(row: dict[str, Any]) -> dict[str, Any]:
    messages = row.get("messages") or []
    content = (messages[0].get("content") or "") if messages else ""
    home = home_from_static_context(content)
    converted = [
        {
            **messages[0],
            "content": compact_prompt.render_system_prompt(
                home, compact_prompt.current_date_line(datetime(2026, 1, 1, 12, 0))
            ),
        }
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