from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from homellm_format import (
    STATIC_CONTEXT_HEADER,
    homellm_training_row,
    home_from_static_context,
    render_system_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
EXPORT_SCRIPT = ROOT / "scripts" / "export_llamafactory_view.py"
SMOKE_CANONICAL = ROOT / "fixtures" / "sayso_lfm_smoke.jsonl"

FIXTURE_HOME = {
    "entities": [
        {
            "name": "Kitchen Counter Lights",
            "domain": "light",
            "area": "Kitchen",
            "attributes": {"brightness": 200},
        },
        {
            "name": "Hallway Light",
            "domain": "light",
            "attributes": {"rgb_color": [255, 0, 0]},
        },
        {
            "name": "Living Room Fan",
            "domain": "fan",
            "area": "Living Room",
            "aliases": ["the fan"],
            "attributes": {"volume_level": 0.4},
        },
    ]
}

EXPECTED_SYSTEM_PROMPT = (
    "You are 'Al', a helpful AI Assistant that controls the devices in a house. "
    "Complete the following task as instructed with the information provided only.\n"
    "Devices:\n"
    "light.hallway_light 'Hallway Light' = unknown;[255, 0, 0]\n"
    "## Area: Kitchen\n"
    "light.kitchen_counter_lights 'Kitchen Counter Lights' = unknown;200\n"
    "## Area: Living Room\n"
    "fan.living_room_fan 'Living Room Fan' = unknown;0.4\n"
    "fan.living_room_fan 'the fan' = unknown;0.4\n"
    "The current time and date is 12:00 PM on Thursday January 01, 2026\n"
    "User instruction:"
)

STATIC_CONTEXT = "\n".join(
    [
        STATIC_CONTEXT_HEADER,
        "- names: Kitchen Counter Lights",
        "  domain: light",
        "  areas: Kitchen",
        "- names: Hallway Light, hallway lamp",
        "  domain: light",
    ]
)


def _training_row() -> dict:
    return {
        "messages": [
            {"role": "system", "content": STATIC_CONTEXT, "train_on_turn": False},
            {
                "role": "user",
                "content": "turn on the hallway light",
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
                            "arguments": json.dumps({"name": "Hallway Light"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": json.dumps(
                    {"tool": "intent__HassTurnOn", "result": "Success"}
                ),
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


def test_render_system_prompt_pins_bytes_for_fixture_home() -> None:
    assert render_system_prompt(FIXTURE_HOME) == EXPECTED_SYSTEM_PROMPT


def test_home_from_static_context_round_trips_into_rendered_prompt() -> None:
    home = home_from_static_context(STATIC_CONTEXT)
    assert home["entities"][0]["name"] == "Kitchen Counter Lights"
    assert home["entities"][0]["aliases"] == []
    assert home["entities"][1]["aliases"] == ["hallway lamp"]
    rendered = render_system_prompt(home)
    assert "light.hallway_light 'Hallway Light' = unknown" in rendered
    assert "## Area: Kitchen" in rendered


def test_homellm_training_row_strips_namespaced_tool_names() -> None:
    converted = homellm_training_row(_training_row())
    messages = converted["messages"]
    assert messages[0]["content"] == render_system_prompt(
        home_from_static_context(STATIC_CONTEXT)
    )
    call = messages[2]["tool_calls"][0]
    assert call["function"]["name"] == "HassTurnOn"
    tool_content = json.loads(messages[3]["content"])
    assert tool_content == {"tool": "HassTurnOn", "result": "Success"}
    tools = converted["tools"]
    assert [tool["function"]["name"] for tool in tools] == [
        "HassBroadcast",
        "HassTurnOn",
    ]
    for tool in tools:
        assert tool["function"]["strict"] is True
    assert converted["metadata"] == {"family": "turn_on"}


def test_export_rejects_unsupported_prompt_format(tmp_path: Path) -> None:
    config = tmp_path / "bad.yaml"
    config.write_text("prompt_format: chatml\n", encoding="utf-8")
    out = tmp_path / "rendered.jsonl"
    cmd = [
        sys.executable,
        str(EXPORT_SCRIPT),
        str(SMOKE_CANONICAL),
        "-o",
        str(out),
        "--dataset-name",
        "sayso_homellm_smoke",
        "--config",
        str(config),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode != 0
    assert "unsupported prompt_format" in proc.stderr


def test_render_homellm_v18_config_selects_homellm_format() -> None:
    config_path = ROOT / "configs" / "render_homellm_v18.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert cfg == {"prompt_format": "homellm"}