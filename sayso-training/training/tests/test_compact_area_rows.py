from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from generators.config import GeneratorConfig
from generators.context import area_context_for, compact_home, emit_compact_row
from generators.rendering import render_example, scenario_to_spec
from generators.scenarios import build_scenario
from generators.validation import validate_emitted_row
from sayso_contract import compact_prompt

V23_RECIPE = Path(__file__).resolve().parents[1] / "configs" / "generation" / "full_sft_v18_compact_v23.yaml"
DATE_LINE = compact_prompt.current_date_line(datetime(2026, 1, 1, 12, 0))


def _spec(utterance: str) -> dict:
    spec = scenario_to_spec(
        build_scenario(index=3, seed=20261208, capability="lights", operation="turn_on", home_size=12)
    )
    spec["utterance"] = utterance
    return spec


@pytest.mark.parametrize("utterance", ["Turn on the kitchen lights.", "Turn off the lights."])
def test_compact_area_system_prompt_is_saso_renderer_output(utterance: str) -> None:
    spec = _spec(utterance)
    row = render_example(spec)
    emitted = emit_compact_row(row, "compact_area")
    user = next(m["content"] for m in emitted["messages"] if m["role"] == "user")
    expected = compact_prompt.render_area_system_prompt(
        compact_home(spec["home"]), DATE_LINE, area_context_for(spec["home"], user)
    )
    assert emitted["messages"][0]["content"] == expected
    assert emitted["metadata"]["contract"] == "compact_area_v1"
    assert validate_emitted_row(emitted) is None


@pytest.mark.parametrize("utterance", ["Turn on the kitchen lights.", "Turn off the lights."])
def test_compact_area_prompt_ends_with_area_context_block(utterance: str) -> None:
    spec = _spec(utterance)
    system = emit_compact_row(render_example(spec), "compact_area")["messages"][0]["content"]
    lines = system.split("\n")
    assert lines[-4] == "Area context:"
    assert lines[-3].startswith("satellite_area: ")
    assert lines[-2].startswith("target_area: ")
    assert lines[-1].startswith("target_area_source: ")
    assert lines[-5] == "User instruction:"


def test_compact_row_is_unchanged_by_compact_area_support() -> None:
    spec = _spec("Turn on the kitchen lights.")
    row = render_example(spec)
    emitted = emit_compact_row(row, "compact")
    user = next(m["content"] for m in emitted["messages"] if m["role"] == "user")
    expected = compact_prompt.render_system_prompt(compact_home(spec["home"]), DATE_LINE)
    assert emitted["messages"][0]["content"] == expected
    assert "Area context:" not in expected
    assert emitted["metadata"]["contract"] == "compact_v2"
    assert user == "Turn on the kitchen lights."
    assert validate_emitted_row(emitted) is None


def test_v23_recipe_selects_compact_area_format() -> None:
    config = GeneratorConfig.from_yaml(V23_RECIPE, repo_root=Path(__file__).resolve().parents[2])
    assert config.prompt_format == "compact_area"
