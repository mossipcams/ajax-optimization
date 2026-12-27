from __future__ import annotations

import json
from pathlib import Path

import pytest

from generators.config import GeneratorConfig
from generators.coverage import row_calls
from generators.pipeline import _feasible_area_distribution, run_generation
from generators.scenarios import area as area_scenarios
from generators.validation import _static_entities

TRAINING = Path(__file__).resolve().parents[1]
V2 = TRAINING / "configs" / "area_distribution_v2.json"
V3 = TRAINING / "configs" / "area_distribution_v3.json"
V26_YAML = TRAINING / "configs/generation/full_sft_v18_compact_v26.yaml"
SEED = 20261222
COUNT = 2000


def test_v3_distribution_differs_from_v2_only_in_the_whole_area_weights() -> None:
    v2 = json.loads(V2.read_text())
    v3 = json.loads(V3.read_text())
    assert v2["version"] == 2
    assert v3["version"] == 3
    assert v3["description"] != v2["description"]
    assert v3["min_satellite_area_share_of_actionable_rows"] == v2["min_satellite_area_share_of_actionable_rows"]
    assert set(v3["scenarios"]) == set(v2["scenarios"])
    changed = {name for name in v2["scenarios"] if v2["scenarios"][name] != v3["scenarios"][name]}
    assert changed == {"implicit_satellite_area", "explicit_area", "area_wide_action"}
    assert v3["scenarios"]["implicit_satellite_area"] == {"per_1000": 8, "min": 0}
    assert v3["scenarios"]["explicit_area"] == {"per_1000": 8, "min": 0}
    assert v3["scenarios"]["area_wide_action"] == {"per_1000": 6, "min": 0}
    assert v2["scenarios"]["implicit_satellite_area"] == {"per_1000": 5, "min": 0}
    assert v2["scenarios"]["explicit_area"] == {"per_1000": 4, "min": 0}
    assert v2["scenarios"]["area_wide_action"] == {"per_1000": 3, "min": 0}
    total = lambda plan: sum(rule["per_1000"] for rule in plan["scenarios"].values())
    assert total(v2) == 56
    assert total(v3) == 66


def test_v26_config_loads_with_the_v3_distribution_and_lock_light_rate() -> None:
    config = GeneratorConfig.from_yaml(V26_YAML, repo_root=TRAINING.parent)
    assert config.area_distribution_path == V3
    assert config.lock_light_pair_rate == 0.6
    assert config.allocations["multi_action"] == 0.015
    assert config.allocations["ordinary"] == 0.55
    assert sum(config.allocations.values()) == 1.0
    assert "sayso_full_sft_v26_compact_20261222" in config.output_path.name
    assert config.manifest_path is not None
    assert "sayso_full_sft_v26_compact_20261222" in config.manifest_path.name


def test_feasible_area_distribution_raises_on_a_bad_plan_and_skips_only_infeasible_counts(tmp_path) -> None:
    config = GeneratorConfig.from_yaml(V26_YAML, repo_root=TRAINING.parent)
    config.count = COUNT
    assert _feasible_area_distribution(config) == V3
    config.count = 1
    assert _feasible_area_distribution(config) is None
    plan = area_scenarios.load_distribution(V3)
    path = tmp_path / "plan.json"
    config.area_distribution_path = path
    path.write_text(json.dumps({**plan, "version": 99}))
    with pytest.raises(ValueError, match="unknown area distribution version 99"):
        _feasible_area_distribution(config)
    path.write_text(json.dumps({**plan, "scenarios": {}}))
    with pytest.raises(ValueError, match="scenarios mismatch"):
        _feasible_area_distribution(config)


def _domains(row: dict) -> dict[str, str]:
    system = next(message["content"] for message in row["messages"] if message["role"] == "system")
    return {entry["names"][0]: entry["domain"] for entry in _static_entities(system) if entry["names"]}


def test_v26_sample_passes_validation_and_contains_pairs_and_whole_area_lights(tmp_path) -> None:
    config = GeneratorConfig.from_yaml(V26_YAML, repo_root=TRAINING.parent)
    config.count = COUNT
    config.seed = SEED
    config.output_path = tmp_path / "sayso_full_sft_v26_compact_20261222.jsonl"
    config.manifest_path = tmp_path / "sayso_full_sft_v26_compact_20261222.manifest.json"
    result = run_generation(config)
    assert len(result["rows"]) == COUNT
    hygiene = result["stats"]["hygiene"]
    assert hygiene["invalid_rows"] == 0
    assert hygiene["invalid_calls"] == 0
    assert hygiene["contaminated"] == 0
    pairs = 0
    for row in result["rows"]:
        calls = row_calls(row)
        if len(calls) == 2 and sorted(_domains(row).get(call["arguments"].get("name"), "") for call in calls) == ["light", "lock"]:
            pairs += 1
    assert pairs >= 5
    plan = area_scenarios.load_distribution(V3)
    assert "area_distribution" in result["stats"]
    assert result["stats"]["area_distribution"]["required"] == area_scenarios.required_counts(plan, COUNT)
    whole_area_lights = [
        call
        for row in result["rows"]
        for call in row_calls(row)
        if call["name"].endswith(("HassTurnOn", "HassTurnOff"))
        and "area" in call["arguments"]
        and "name" not in call["arguments"]
        and call["arguments"].get("domain") == ["light"]
    ]
    assert len(whole_area_lights) >= 10
