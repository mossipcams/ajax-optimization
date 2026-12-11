from __future__ import annotations

import random
from pathlib import Path

from generators import row_generation
from generators.config import GeneratorConfig
from generators.deduplication import DuplicateTracker
from generators.homes import _REAL_SHAPE_MODEL_NAMES, _REAL_SHAPE_SWITCH_NAMES
from generators.row_generation import generate_row
from generators.scenarios.core import build_scenario

_RECIPE = """version: 1
count: 10
seed: 7
split: train
output: out.jsonl
generation:
{body}
"""


def _config(tmp_path: Path, body: str) -> GeneratorConfig:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(_RECIPE.format(body=body), encoding="utf-8")
    return GeneratorConfig.from_yaml(recipe, repo_root=tmp_path)


def _markers(home: dict) -> set[str]:
    found = set()
    if "Bedroom" in home["areas"]:
        found.add("area")
    for entity in home["entities"]:
        name = entity["name"]
        if name in _REAL_SHAPE_SWITCH_NAMES or name.endswith(" Switch"):
            found.add("switch")
        if name in _REAL_SHAPE_MODEL_NAMES or name.endswith(" 2"):
            found.add("name")
    return found


def _scenario_home(index: int, real_shape_rate: float) -> dict:
    scenario = build_scenario(
        index=index,
        seed=90210 + index,
        capability="lights",
        operation="turn_on",
        home_size=32,
        real_shape_rate=real_shape_rate,
    )
    return scenario["home"]


def test_config_reads_real_shape_rate(tmp_path: Path) -> None:
    assert _config(tmp_path, "  real_shape_rate: 0.5\n").real_shape_rate == 0.5


def test_config_defaults_real_shape_rate_to_zero(tmp_path: Path) -> None:
    assert _config(tmp_path, "  bare_name_rate: 0.2\n").real_shape_rate == 0.0


def test_rate_zero_home_never_has_real_shape() -> None:
    for index in range(12):
        home = _scenario_home(index, 0.0)
        assert not _markers(home), home["home_id"]


def test_rate_one_home_can_have_real_shape() -> None:
    seen: set[str] = set()
    for index in range(24):
        seen |= _markers(_scenario_home(index, 1.0))
    assert "area" in seen
    assert seen & {"switch", "name"}


def test_row_path_passes_real_shape_rate(tmp_path: Path, monkeypatch) -> None:
    original = row_generation.build_scenario
    homes: list[dict] = []

    def spy(**kwargs):
        scenario = original(**kwargs)
        homes.append(scenario["home"])
        return scenario

    monkeypatch.setattr(row_generation, "build_scenario", spy)
    config = _config(tmp_path, "  real_shape_rate: 1.0\n")
    for index in range(8):
        slot = {
            "index": index,
            "family": None,
            "robustness": "ordinary",
            "capability": "lights",
            "operation": "turn_on",
            "tier": None,
            "home_size": 32,
            "area_scenario": None,
            "grounding": None,
        }
        generate_row(slot, config, random.Random(index), excluded=set(), dup_tracker=DuplicateTracker())
    assert homes
    seen = set().union(*(_markers(home) for home in homes))
    assert seen & {"area", "switch", "name"}
