from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from generators import row_generation
from generators.config import GeneratorConfig
from generators.deduplication import DuplicateTracker
from generators.gold import set_clean_area_elsewhere_rate
from generators.context import system_prompt
from generators.pipeline import enforce_hygiene, run_generation
from generators.scenarios.core import build_scenario
from generators.tools import production_catalog
from generators.validation import (
    _static_entities,
    check_fuzzy_eval_overlap,
    gate_areas,
    gate_call_referents,
    gate_named_device_calls,
)

TRAINING_ROOT = Path(__file__).resolve().parents[1]
SAYSO_ROOT = TRAINING_ROOT.parent
REPO_ROOT = SAYSO_ROOT.parent
V25_RECIPE = TRAINING_ROOT / "configs" / "generation" / "full_sft_v18_compact_v25.yaml"
MAX_ATTEMPTS = 200

HOME = {
    "areas": ["Study", "Pantry"],
    "entities": [
        {"name": "Pantry Floor Bot", "domain": "vacuum", "capability": "vacuums",
         "capabilities": ["start", "return_home", "clean_area"], "area": "Pantry", "aliases": [],
         "entity_id": "vacuum.pantry_floor_bot"},
        {"name": "Study Desk Light", "domain": "light", "capability": "lights",
         "capabilities": ["on", "off", "brightness"], "area": "Study", "aliases": [],
         "entity_id": "light.study_desk_light"},
    ],
}


@pytest.fixture(autouse=True)
def _reset_clean_area_rate():
    set_clean_area_elsewhere_rate(0.0)
    yield
    set_clean_area_elsewhere_rate(0.0)


def _row(call_name, arguments, utterance):
    return {
        "messages": [
            {"role": "system", "content": system_prompt(HOME, utterance), "train_on_turn": False},
            {"role": "user", "content": utterance, "train_on_turn": False},
            {
                "role": "assistant",
                "content": "",
                "train_on_turn": True,
                "tool_calls": [{
                    "id": "call_0", "type": "function",
                    "function": {"name": call_name, "arguments": json.dumps(arguments)},
                }],
            },
        ],
        "tools": production_catalog(HOME),
        "metadata": {},
    }


def _clean_area_slot(index: int) -> dict:
    return {
        "index": index,
        "family": "ordinary",
        "capability": "vacuums",
        "operation": "clean_area",
        "home_size": 24,
    }


def _rows(config: GeneratorConfig, count: int) -> list[dict]:
    tracker = DuplicateTracker()
    rows = []
    for index in range(count):
        for attempt in range(MAX_ATTEMPTS):
            rng = random.Random(config.seed + index * MAX_ATTEMPTS + attempt)
            row, _ = row_generation.generate_row(
                {**_clean_area_slot(index), "index": index}, config, rng,
                excluded=set(), dup_tracker=tracker, attempt=attempt,
                stt_remaining=config.count, stt_log_remaining=config.count, rows_remaining=config.count,
            )
            if row is not None:
                rows.append(row)
                break
        else:
            raise AssertionError(f"no accepted row for slot {index}")
    return rows


def _vacuum_call(row: dict) -> tuple[str, str, str, str]:
    system = next(m["content"] for m in row["messages"] if m["role"] == "system")
    utterance = next(m["content"] for m in row["messages"] if m["role"] == "user")
    for message in row["messages"]:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if str(function.get("name", "")).endswith("HassVacuumCleanArea"):
                args = json.loads(function["arguments"])
                return args["name"], args["area"], system, utterance
    raise AssertionError("no CleanArea call")


def _vacuum_entity_area(system: str, vacuum_name: str) -> str:
    entry = next(entry for entry in _static_entities(system) if vacuum_name in entry["names"])
    return entry["areas"][0]


def _vacuum_only_config(**overrides) -> GeneratorConfig:
    return GeneratorConfig(
        count=48,
        seed=8080,
        stt_noise_rate=0,
        stt_log_rate=0,
        area_distribution_path=None,
        allocations={"ordinary": 1.0},
        ordinary_ops=(("vacuums", "clean_area"),),
        **overrides,
    )


def test_clean_area_may_clean_an_area_other_than_the_vacuums_own():
    row = _row(
        "vacuum__HassVacuumCleanArea",
        {"name": "Pantry Floor Bot", "area": "Study"},
        "have the pantry floor bot clean the study",
    )
    assert gate_named_device_calls(row) is None
    assert gate_areas(row) is None


def test_non_clean_area_call_outside_its_area_is_still_rejected():
    row = _row(
        "intent__HassTurnOn",
        {"name": "Study Desk Light", "area": "Pantry"},
        "turn on the study desk light in the pantry",
    )
    assert gate_named_device_calls(row) == "target_outside_area"


def test_clean_area_with_an_area_not_in_the_home_is_still_unknown_area():
    row = _row(
        "vacuum__HassVacuumCleanArea",
        {"name": "Pantry Floor Bot", "area": "Conservatory"},
        "have the pantry floor bot clean the conservatory",
    )
    assert gate_named_device_calls(row) is None
    assert gate_areas(row) == "unknown_area"


def test_knob_defaults_off_and_is_not_serialised():
    config = GeneratorConfig(count=10, seed=1)
    assert config.clean_area_elsewhere_rate == 0.0
    assert "clean_area_elsewhere_rate" not in config.to_dict()


def test_v25_recipe_sets_clean_area_elsewhere_rate():
    config = GeneratorConfig.from_yaml(V25_RECIPE, repo_root=SAYSO_ROOT)
    assert config.clean_area_elsewhere_rate == 0.5
    assert config.to_dict()["clean_area_elsewhere_rate"] == 0.5


def test_knob_off_leaves_clean_area_on_entity_area():
    for index in range(30):
        scenario = build_scenario(
            index=index, seed=900 + index, capability="vacuums",
            operation="clean_area", home_size=24,
        )
        entity = scenario["target_entity"]
        call = scenario["expected"]["calls"][0]
        assert call["arguments"]["area"] == entity["area"]
        assert "vacuum_clean_elsewhere" not in scenario


def test_elsewhere_targets_another_home_area():
    set_clean_area_elsewhere_rate(1.0)
    for index in range(40):
        scenario = build_scenario(
            index=index, seed=1100 + index, capability="vacuums",
            operation="clean_area", home_size=24,
        )
        entity = scenario["target_entity"]
        cleaned = scenario["expected"]["calls"][0]["arguments"]["area"]
        assert cleaned != entity["area"]
        home_areas = set(scenario["home"].get("areas") or []) | {
            e["area"] for e in scenario["home"]["entities"]
        }
        assert cleaned in home_areas
        assert scenario.get("vacuum_clean_elsewhere")


def test_knob_on_rows_pass_generation_and_hygiene():
    config = GeneratorConfig(
        count=120, seed=9090, stt_noise_rate=0, stt_log_rate=0, clean_area_elsewhere_rate=1.0
    )
    rows = _rows(config, 80)
    elsewhere_rows = []
    for row in rows:
        name, cleaned, system, utterance = _vacuum_call(row)
        assert cleaned in system
        assert gate_named_device_calls(row) is None
        assert gate_call_referents(row) is None
        assert gate_areas(row) is None
        if not row["metadata"].get("stt_corruption"):
            assert not check_fuzzy_eval_overlap(utterance)
        if cleaned != _vacuum_entity_area(system, name):
            elsewhere_rows.append(row)
    assert len(elsewhere_rows) >= 50
    enforce_hygiene(rows, len(rows), require_datetime=False)


def _materialise_archive_sayso(extract: Path) -> Path:
    archive = subprocess.run(
        ["git", "archive", "HEAD", "sayso-training"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["tar", "-xf", "-", "-C", str(extract)],
        input=archive.stdout,
        check=True,
    )
    sayso = extract / "sayso-training"
    for name in ("schemas", "vendor"):
        target = sayso / name
        source = SAYSO_ROOT / name
        resolved = source.resolve() if source.is_symlink() else source
        if target.exists() or target.is_symlink():
            if target.is_symlink():
                target.unlink()
            elif target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        shutil.copytree(resolved, target, dirs_exist_ok=True)
    return sayso / "training"


def test_knob_off_byte_identical_to_head_archive(tmp_path):
    work_rows = run_generation(_vacuum_only_config())["rows"]
    extract = tmp_path / "archive"
    extract.mkdir()
    training_path = _materialise_archive_sayso(extract)
    env = {**os.environ, "PYTHONPATH": str(training_path)}
    script = f"""
import json, sys
sys.path.insert(0, {json.dumps(str(training_path))})
from generators.config import GeneratorConfig
from generators.pipeline import run_generation
cfg = GeneratorConfig(
    count=48, seed=8080, stt_noise_rate=0, stt_log_rate=0,
    area_distribution_path=None, allocations={{"ordinary": 1.0}},
    ordinary_ops=(("vacuums", "clean_area"),),
)
print(json.dumps(run_generation(cfg)["rows"], sort_keys=True))
"""
    head = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert json.loads(head) == work_rows