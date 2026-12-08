from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from compact_format import compact_training_row
from homellm_format import home_from_static_context

from sayso_contract import compact_prompt

ROOT = Path(__file__).resolve().parents[1]
EXPORT_SCRIPT = ROOT / "scripts" / "export_llamafactory_view.py"
SMOKE_CANONICAL = ROOT / "fixtures" / "sayso_lfm_smoke.jsonl"
COMPACT_CONFIG = ROOT / "configs" / "render_compact_v18.yaml"

STATIC_CONTEXT = "\n".join(
    [
        "Static Context: An overview of the areas and the devices in this smart home:",
        "- names: Kitchen Counter Lights, kitchen lights",
        "  domain: light",
        "  areas: Kitchen",
        "- names: Bob's Lamp",
        "  domain: light",
        "- names: Hallway Fan",
        "  domain: fan",
    ]
)

AREA_CONTEXT = "\n".join(
    [
        "Area context:",
        "satellite_area: none",
        "target_area: Kitchen",
        "target_area_source: explicit",
    ]
)


def _canonical_row() -> dict:
    system = "\n".join(
        ["You are SaySo, a local Home Assistant voice agent.", STATIC_CONTEXT, AREA_CONTEXT]
    )
    return {
        "messages": [
            {"role": "system", "content": system, "train_on_turn": False},
            {
                "role": "user",
                "content": "turn on the kitchen lights",
                "train_on_turn": False,
            },
            {
                "role": "assistant",
                "content": "",
                "train_on_turn": False,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "intent__HassTurnOn",
                            "arguments": json.dumps({"name": "Kitchen Counter Lights"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": json.dumps({"tool": "intent__HassTurnOn", "result": "Success"}),
                "train_on_turn": False,
                "tool_call_id": "call_1",
            },
            {"role": "assistant", "content": "Done.", "train_on_turn": True},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "intent__HassTurnOn",
                    "description": "Turn on",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "assist_satellite__HassBroadcast",
                    "description": "Broadcast",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ],
        "metadata": {"family": "turn_on"},
    }


def test_system_prompt_matches_sayso_compact_render() -> None:
    row = _canonical_row()
    converted = compact_training_row(row)
    devices = home_from_static_context(row["messages"][0]["content"])["entities"]
    expected = compact_prompt.render_system_prompt(devices, AREA_CONTEXT)
    assert converted["messages"][0]["content"] == expected
    assert "also called: kitchen lights" in expected
    assert "Bob's Lamp" in expected


def test_compact_training_row_plain_names_and_specs() -> None:
    converted = compact_training_row(_canonical_row())
    messages = converted["messages"]
    assert messages[2]["tool_calls"][0]["function"]["name"] == "HassTurnOn"
    tool_content = json.loads(messages[3]["content"])
    assert tool_content == {"tool": "HassTurnOn", "result": "Success"}
    assert [tool["function"]["name"] for tool in converted["tools"]] == [
        "HassBroadcast",
        "HassTurnOn",
    ]
    assert converted["tools"] == compact_prompt.plain_tool_specs(_canonical_row()["tools"])
    assert converted["metadata"] == {"family": "turn_on"}
    assert [message["train_on_turn"] for message in messages] == [
        False,
        False,
        False,
        False,
        True,
    ]


def test_row_without_area_context_block_raises() -> None:
    row = _canonical_row()
    system = row["messages"][0]["content"]
    row["messages"][0]["content"] = system[: -len(AREA_CONTEXT)].rstrip("\n")
    with pytest.raises(ValueError, match="Area context"):
        compact_training_row(row)


@pytest.mark.slow
def test_export_cli_writes_compact_views(tmp_path: Path) -> None:
    row = json.loads(SMOKE_CANONICAL.read_text(encoding="utf-8").splitlines()[0])
    system = row["messages"][0]["content"]
    row["messages"][0]["content"] = "\n".join([system, AREA_CONTEXT])
    fixture = tmp_path / "smoke_with_area.jsonl"
    fixture.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "rendered_compact.jsonl"
    cmd = [
        sys.executable,
        str(EXPORT_SCRIPT),
        str(fixture),
        "-o",
        str(out),
        "--dataset-name",
        "sayso_compact_smoke",
        "--config",
        str(COMPACT_CONFIG),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert lines
    rendered = json.loads(lines[0])
    assert compact_prompt._INTRO[0] in rendered["instruction"]
    assert "Area context:" in rendered["instruction"]


def test_render_compact_v18_config_selects_compact_format() -> None:
    cfg = yaml.safe_load(COMPACT_CONFIG.read_text(encoding="utf-8"))
    assert cfg == {"prompt_format": "compact"}