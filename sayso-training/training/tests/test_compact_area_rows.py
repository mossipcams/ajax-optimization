from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from adapters.schema import ALLOWED_HASS_TOOLS
from generators.config import GeneratorConfig
from generators.context import area_context_for, compact_home, emit_compact_row
from generators.rendering import render_example, scenario_to_spec
from generators.scenarios import build_scenario
from generators.validation import validate_emitted_row
from sayso_contract import area_context, compact_prompt

V23_RECIPE = Path(__file__).resolve().parents[1] / "configs" / "generation" / "full_sft_v18_compact_v23.yaml"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATE_LINE = compact_prompt.current_date_line(datetime(2026, 1, 1, 12, 0))


def _spec(utterance: str) -> dict:
    spec = scenario_to_spec(
        build_scenario(index=3, seed=20261208, capability="lights", operation="turn_on", home_size=12)
    )
    spec["utterance"] = utterance
    return spec


def _saso_eval_messages(spec: dict, row: dict[str, Any]) -> list[dict[str, Any]]:
    utterance = spec["utterance"]
    system = compact_prompt.render_area_system_prompt(
        compact_home(spec["home"]), DATE_LINE, area_context_for(spec["home"], utterance)
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": utterance}]
    return area_context.tools_before_area_messages(messages, compact_prompt.plain_tool_specs(row["tools"]))


@pytest.mark.parametrize("utterance", ["Turn on the kitchen lights.", "Turn off the lights."])
def test_compact_area_messages_equal_saso_eval_render_path(utterance: str) -> None:
    spec = _spec(utterance)
    row = render_example(spec)
    emitted = emit_compact_row(row, "compact_area")
    expected = _saso_eval_messages(spec, row)
    assert [{"role": m["role"], "content": m["content"]} for m in emitted["messages"][:2]] == expected
    assert emitted["tools"] == []
    assert emitted["metadata"]["contract"] == "compact_area_v1"
    assert validate_emitted_row(emitted) is None


@pytest.mark.parametrize("utterance", ["Turn on the kitchen lights.", "Turn off the lights."])
def test_compact_area_tool_list_is_inlined_once_before_area_block(utterance: str) -> None:
    system = emit_compact_row(render_example(_spec(utterance)), "compact_area")["messages"][0]["content"]
    assert system.count("List of tools:") == 1
    assert system.index("List of tools:") < system.index("\nArea context:\n")
    lines = system.split("\n")
    assert lines[-4] == "Area context:"
    assert lines[-3].startswith("satellite_area: ")
    assert lines[-2].startswith("target_area: ")
    assert lines[-1].startswith("target_area_source: ")
    assert lines[-5].startswith("List of tools: [")


def _emitted_area_row(utterance: str) -> dict[str, Any]:
    return emit_compact_row(render_example(_spec(utterance)), "compact_area")


def _inlined_tool_names(row: dict[str, Any]) -> set[str]:
    system = row["messages"][0]["content"]
    line = next(line for line in system.split("\n") if line.startswith("List of tools: "))
    return {tool["function"]["name"] for tool in json.loads(line[len("List of tools: ") :])}


@pytest.mark.parametrize("utterance", ["Turn on the kitchen lights.", "Turn off the lights."])
def test_compact_area_row_passes_validation(utterance: str) -> None:
    assert validate_emitted_row(_emitted_area_row(utterance)) is None


def test_compact_area_row_without_tool_list_is_rejected() -> None:
    row = _emitted_area_row("Turn on the kitchen lights.")
    system = row["messages"][0]["content"]
    kept = [line for line in system.split("\n") if not line.startswith("List of tools: ")]
    row["messages"][0] = {**row["messages"][0], "content": "\n".join(kept)}
    assert validate_emitted_row(row) == "compact_area_tool_list_missing"


def test_compact_area_call_to_tool_not_inlined_is_rejected() -> None:
    row = _emitted_area_row("Turn on the kitchen lights.")
    not_inlined = sorted(ALLOWED_HASS_TOOLS - _inlined_tool_names(row))[0]
    row["messages"].append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": not_inlined, "arguments": "{}"}}
            ],
        }
    )
    assert validate_emitted_row(row) == "compact_call_not_allowed"


def test_compact_row_is_unchanged_by_compact_area_support() -> None:
    spec = _spec("Turn on the kitchen lights.")
    row = render_example(spec)
    emitted = emit_compact_row(row, "compact")
    user = next(m["content"] for m in emitted["messages"] if m["role"] == "user")
    expected = compact_prompt.render_system_prompt(compact_home(spec["home"]), DATE_LINE)
    assert emitted["messages"][0]["content"] == expected
    assert "Area context:" not in expected
    assert "List of tools:" not in expected
    assert emitted["metadata"]["contract"] == "compact_v2"
    assert user == "Turn on the kitchen lights."
    assert validate_emitted_row(emitted) is None


def test_v23_recipe_selects_compact_area_format() -> None:
    config = GeneratorConfig.from_yaml(V23_RECIPE, repo_root=REPO_ROOT)
    assert config.prompt_format == "compact_area"
