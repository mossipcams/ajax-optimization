from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest

from generators import row_generation
from generators.config import GeneratorConfig
from generators.deduplication import DuplicateTracker
from generators.homes import _eval_entity_names
from generators.pipeline import enforce_hygiene, run_generation
from generators.scenarios import area as area_scenarios
from generators.validation import check_fuzzy_eval_overlap

TRAINING = Path(__file__).resolve().parents[1]
V2 = TRAINING / "configs" / "area_distribution_v2.json"
SEED = 20261214
INDICES = range(60)
NEW = tuple(area_scenarios.V25_SCENARIOS)


def _calls(row: dict) -> list[tuple[str, dict]]:
    return [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for message in row["messages"]
        for call in message.get("tool_calls") or []
    ]


def _word(noun: str, name: str) -> bool:
    return re.search(rf"\b{noun}\b", name.casefold()) is not None


def test_v1_distribution_and_scenarios_are_unchanged() -> None:
    plan = area_scenarios.load_distribution()
    assert plan["version"] == 1
    assert set(plan["scenarios"]) == set(area_scenarios.SCENARIOS)
    assert not set(NEW) & set(area_scenarios.SCENARIOS)


def test_v2_distribution_keeps_v1_total_and_swaps_the_duplicate_scenario() -> None:
    v1 = area_scenarios.load_distribution()
    v2 = area_scenarios.load_distribution(V2)
    assert v2["version"] == 2
    assert set(v2["scenarios"]) == (set(v1["scenarios"]) - {"duplicate_name_clarification"}) | set(NEW)
    total = lambda plan: sum(rule["per_1000"] for rule in plan["scenarios"].values())
    assert total(v2) == total(v1)
    assert area_scenarios.assert_required_counts_feasible(v2, 40000)


def test_distribution_versions_stay_strict(tmp_path) -> None:
    v2 = json.loads(V2.read_text())
    missing = {**v2, "scenarios": {k: v for k, v in v2["scenarios"].items() if k != "generic_noun_in_satellite_area"}}
    path = tmp_path / "missing.json"
    path.write_text(json.dumps(missing))
    with pytest.raises(ValueError, match="missing=\\['generic_noun_in_satellite_area'\\]"):
        area_scenarios.load_distribution(path)
    v1 = area_scenarios.load_distribution()
    v1["scenarios"]["implicit_satellite_area_turn_on"] = {"per_1000": 1, "min": 0}
    path.write_text(json.dumps(v1))
    with pytest.raises(ValueError, match="unknown=\\['implicit_satellite_area_turn_on'\\]"):
        area_scenarios.load_distribution(path)
    path.write_text(json.dumps({**v2, "version": 99}))
    with pytest.raises(ValueError, match="unknown area distribution version"):
        area_scenarios.load_distribution(path)


def test_v25_config_points_at_the_v2_distribution() -> None:
    config = GeneratorConfig.from_yaml(
        TRAINING / "configs/generation/full_sft_v18_compact_v25.yaml", repo_root=TRAINING.parent
    )
    assert config.area_distribution_path == V2
    assert config.absent_device_type_share == 0.5
    assert "v25" in config.output_path.name and "20261214" in config.output_path.name


def test_duplicate_clarify_variant_has_no_lamp_in_the_satellite_area() -> None:
    for index in INDICES:
        spec = area_scenarios.build_area_spec("duplicate_name_clarification_outside_satellite_area", index, SEED)
        satellite = spec["home"]["sayso_entity_area"]
        in_satellite = [e["name"] for e in spec["home"]["entities"] if e["area"] == satellite]
        assert not any(_word("lamp", name) for name in in_satellite)
        assert sum(e["name"] == "Lamp" for e in spec["home"]["entities"]) == 2
        assert spec["expected"] == {"kind": "no_action", "response": "clarify", "calls": []}
        assert satellite not in spec["clarify_question"]


def test_generic_noun_rows_act_on_the_satellite_area_entity() -> None:
    seen: set[tuple[str, str]] = set()
    evals = _eval_entity_names()
    for index in INDICES:
        row = area_scenarios.build_row("generic_noun_in_satellite_area", index, SEED)
        spec = area_scenarios.build_area_spec("generic_noun_in_satellite_area", index, SEED)
        context = row["metadata"]["area_context"]
        satellite = context["satellite_area"]
        assert context == {"satellite_area": satellite, "target_area": satellite, "target_area_source": "satellite"}
        user = row["messages"][1]["content"].casefold()
        assert all(area.casefold() not in user for area in spec["home"]["areas"])
        noun = next(n for n in ("lamp", "fan", "plug", "speaker") if _word(n, user))
        matches = [e for e in spec["home"]["entities"] if _word(noun, e["name"])]
        here = [e for e in matches if e["area"] == satellite]
        assert len(here) == 1
        assert any(e["area"] != satellite for e in matches)
        assert not any(e["name"].casefold() in evals for e in matches)
        ((tool, arguments),) = _calls(row)
        assert arguments["name"] == here[0]["name"]
        assert "area" not in arguments
        if tool == "homeassistant__GetLiveContext":
            assert spec["expected"]["kind"] == "status"
            assert spec["operation"] == "query_state"
        else:
            assert tool in {"intent__HassTurnOn", "intent__HassTurnOff"}
            assert arguments["domain"] == [here[0]["domain"]]
        seen.add((noun, tool))
    nouns = {noun for noun, _ in seen}
    tools = {tool for _, tool in seen}
    assert nouns == {"lamp", "fan", "plug", "speaker"}
    assert tools == {"intent__HassTurnOn", "intent__HassTurnOff", "homeassistant__GetLiveContext"}


def test_implicit_turn_on_rows_target_the_satellite_area() -> None:
    for index in INDICES:
        row = area_scenarios.build_row("implicit_satellite_area_turn_on", index, SEED)
        context = row["metadata"]["area_context"]
        assert context["target_area_source"] == "satellite"
        assert _calls(row) == [
            ("intent__HassTurnOn", {"area": context["satellite_area"], "domain": ["light"]})
        ]


@pytest.mark.parametrize("scenario", NEW)
def test_raw_utterances_clear_the_eval_screen(scenario: str) -> None:
    for index in INDICES:
        utterance = area_scenarios.build_area_spec(scenario, index, SEED)["utterance"]
        if scenario == "duplicate_name_clarification_outside_satellite_area":
            continue
        assert not check_fuzzy_eval_overlap(utterance), utterance


def test_eval_screen_probes() -> None:
    for blocked in ("turn off the lamp", "switch the lamp off", "turn on the lights", "did i leave the lamp on"):
        assert check_fuzzy_eval_overlap(blocked)
    for allowed in ("did i leave the light on", "turn on the lights in here"):
        assert not check_fuzzy_eval_overlap(allowed)


def _pipeline_rows() -> list[dict]:
    config = GeneratorConfig(count=60, seed=SEED, stt_noise_rate=0)
    tracker = DuplicateTracker()
    rows: list[dict] = []
    for scenario in NEW:
        for index in range(12):
            slot = {
                "index": index,
                "family": "area",
                "capability": "lights",
                "operation": "turn_off",
                "home_size": 16,
                "area_scenario": scenario,
            }
            row, reason = row_generation.generate_row(
                slot, config, random.Random(index),
                excluded=set(), dup_tracker=tracker, attempt=0,
                stt_remaining=0, stt_log_remaining=0, rows_remaining=config.count,
            )
            assert row is not None, (scenario, index, reason)
            rows.append(row)
    return rows


def test_v25_area_rows_pass_the_generation_path_and_hygiene_gate() -> None:
    rows = _pipeline_rows()
    for row in rows:
        user = next(m["content"] for m in row["messages"] if m["role"] == "user")
        assert not check_fuzzy_eval_overlap(user), user
    stats = enforce_hygiene(rows, len(rows), require_datetime=False)
    assert stats["invalid_rows"] == 0
    assert stats["invalid_calls"] == 0
    assert stats["contaminated"] == 0
    assert stats["conflict_rate"] == 0.0


def test_v2_generation_meets_every_scenario_minimum(tmp_path) -> None:
    plan = area_scenarios.load_distribution(V2)
    for rule in plan["scenarios"].values():
        rule.update(per_1000=0, min=1)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    config = GeneratorConfig.from_yaml(TRAINING / "configs/generation/smoke.yaml", repo_root=TRAINING.parent)
    config.count = 120
    config.seed = 31
    config.area_distribution_path = path
    result = run_generation(config)
    assert len(result["rows"]) == 120
    assert result["stats"]["area_distribution"]["achieved"] == {name: 1 for name in plan["scenarios"]}
