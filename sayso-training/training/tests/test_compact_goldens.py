from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from evals.cases import case_index, load_home
from evals.runner import render_case
from generators.context import emit_compact_row, set_prompt_format
from generators.rendering import render_example, scenario_to_spec
from generators.scenarios import build_scenario
from homellm_format import homellm_training_row, plain_name, render_system_prompt
from sayso_contract import compact_prompt

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "compact_goldens_sample.jsonl"


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_vendored_runner_reproduces_home_llm_goldens(rows: list[dict]) -> None:
    index = case_index()
    for row in rows:
        case = index[row["case_id"]]
        rendered = render_case(case, prompt_format="compact")
        assert rendered["messages"] == row["messages"], row["case_id"]
        assert rendered["tools"] == row["tools"], row["case_id"]


@pytest.fixture
def reset_prompt_format():
    yield
    set_prompt_format("sayso")


def _named_spec(capability: str, operation: str, template: str) -> dict:
    for index in range(200):
        spec = scenario_to_spec(
            build_scenario(
                index=index,
                seed=20261208,
                capability=capability,
                operation=operation,
                home_size=12,
            )
        )
        calls = spec["expected"].get("calls") or []
        name = (calls[0].get("arguments") or {}).get("name") if calls else None
        if name:
            spec["utterance"] = template.format(name=name)
            return spec
    raise AssertionError(f"no named {capability}.{operation} scenario in 200 indexes")


@pytest.mark.parametrize(
    ("capability", "operation", "template"),
    [
        ("lights", "turn_on", "Turn on the {name}."),
        ("timers", "start", "Start the {name} timer."),
        ("switches", "turn_off", "Turn off the {name}."),
    ],
)
def test_generator_compact_rows_match_homellm_rows_same_seed(
    capability: str,
    operation: str,
    template: str,
    reset_prompt_format: None,
):
    spec = _named_spec(capability, operation, template)
    set_prompt_format("sayso")
    homellm_row = homellm_training_row(render_example(spec))
    set_prompt_format("compact")
    emitted = emit_compact_row(render_example(spec))
    assert emitted["messages"] == homellm_row["messages"], capability
    assert emitted["tools"] == homellm_row["tools"], capability
    system = emitted["messages"][0]["content"]
    assert "also called:" not in system
    assert "Area context" not in system
    assert "You are SaySo" not in system
    assert not any(line.startswith("- ") for line in system.splitlines())


def test_homellm_format_delegates_to_compact_prompt(rows: list[dict]) -> None:
    for row in rows:
        home = load_home(row["household"])
        assert render_system_prompt(home) == compact_prompt.render_system_prompt(
            home, compact_prompt.current_date_line(datetime(2026, 1, 1, 12, 0))
        ), row["household"]
        assert plain_name("sayso__HassTurnOn") == "HassTurnOn"
