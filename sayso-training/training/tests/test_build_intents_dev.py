from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "training", ROOT / "vendor" / "SaySo"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from evals import cases as eval_cases

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_intents_dev.py"
_spec = importlib.util.spec_from_file_location("build_intents_dev", SCRIPT)
assert _spec is not None and _spec.loader is not None
bids = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bids
_spec.loader.exec_module(bids)

FIXTURES_YAML = """
floors:
  - id: "main_floor"
    name: "Main Floor"
areas:
  - id: "kitchen_id"
    name: "Kitchen"
    floor: "main_floor"
entities:
  - name: "Kitchen Light"
    id: "light.kitchen_light"
    area: "kitchen_id"
    state: "off"
"""

TURN_ON_YAML = """
language: "en"
entities:
  - name: "Overhead Light"
    domain: "light"
areas:
  - name: "Kitchen"
tests:
  - sentences:
      - "turn on the kitchen overhead light"
    slots:
      name: "Overhead Light"
      area: "Kitchen"
"""

LIST_YAML = """
language: "en"
tests:
  - sentences:
      - "add milk to the list"
    slots:
      item: "milk"
      name: "shopping"
"""

CONTEXT_YAML = """
language: "en"
tests:
  - sentences:
      - "turn on the kitchen light"
    slots:
      area: "Kitchen"
    context:
      area: "Kitchen"
"""


def _seed_tree(root: Path) -> None:
    tests = root / "tests" / "en"
    (tests / "HassTurnOn").mkdir(parents=True)
    (tests / "HassListAddItem").mkdir(parents=True)
    (tests / "_fixtures.yaml").write_text(FIXTURES_YAML)
    (tests / "HassTurnOn" / "name_area.yaml").write_text(TURN_ON_YAML)
    (tests / "HassListAddItem" / "default.yaml").write_text(LIST_YAML)
    (tests / "HassTurnOn" / "context.yaml").write_text(CONTEXT_YAML)


def test_build_intents_dev(tmp_path: Path, monkeypatch) -> None:
    intents_root = tmp_path / "intents"
    _seed_tree(intents_root)
    out_dir = tmp_path / "out"
    summary = bids.build(intents_root, out_dir)

    assert summary["sentences_read"] == 3
    assert summary["cases_written"] == 1
    assert summary["cases_per_intent"] == {"HassTurnOn": 1}
    assert summary["drops"]["blocked_intent_prefix"] == 1
    assert summary["drops"]["context"] == 1

    cases_path = out_dir / "cases" / "intents_dev.jsonl"
    parsed = eval_cases._read_jsonl(cases_path)
    assert len(parsed) == 1
    case = parsed[0]
    assert case.tags == ("intents_dev",)
    assert case.expected["response_type"] == "action"
    assert case.expected["calls"] == [{
        "name": "intent__HassTurnOn",
        "arguments": {"name": "Overhead Light", "area": "Kitchen"},
    }]
    assert case.provenance["source"] == "OHF-Voice/intents tests/en"
    assert case.provenance["source_file"] == "tests/en/HassTurnOn/name_area.yaml"
    assert case.provenance["license"] == "CC-BY-4.0"
    payload = json.loads(cases_path.read_text().strip())
    assert set(payload) == set(eval_cases.REQUIRED_CASE_KEYS)

    reference_home = json.loads((eval_cases.HOMES_DIR / "grounding_kitchen_light_single.json").read_text())
    homes_dir = out_dir / "homes"
    assert sorted(p.stem for p in homes_dir.glob("*.json")) == [
        "intents_dev_HassTurnOn_name_area", "intents_dev_fixtures",
    ]
    for home_path in sorted(homes_dir.glob("*.json")):
        home = json.loads(home_path.read_text())
        assert set(home) == set(reference_home)
        assert home["home_id"] == home_path.stem
    assert case.household == "intents_dev_HassTurnOn_name_area"

    monkeypatch.setattr(eval_cases, "HOMES_DIR", homes_dir)
    loaded = eval_cases.load_home("intents_dev_fixtures")
    assert loaded["entities"][0]["entity_id"] == "light.kitchen_light"
    assert loaded["entities"][0]["area"] == "Kitchen"
    assert loaded["areas"] == {"Kitchen": []}

MERGE_YAML = """
language: "en"
areas:
  - name: "Office"
entities:
  - name: "Kitchen Light"
    id: "light.kitchen_light"
    area: "Office"
  - name: "Sensor Probe"
    domain: "sensor"
  - name: "Living Room TV"
    domain: "media_player"
tests:
  - sentences:
      - "turn off the living room tv"
    intent:
      name: "HassTurnOff"
      slots:
        name: "Living Room TV"
  - sentences:
      - "turn off the garage door"
    intent:
      name: "HassTurnOff"
      slots:
        name: "Garage Door"
"""


def test_build_intents_dev_categories_targets_and_homes(tmp_path: Path) -> None:
    intents_root = tmp_path / "intents"
    _seed_tree(intents_root)
    merge_dir = intents_root / "tests" / "en" / "HassTurnOff"
    merge_dir.mkdir(parents=True)
    (merge_dir / "merge.yaml").write_text(MERGE_YAML)
    out_dir = tmp_path / "out"
    summary = bids.build(intents_root, out_dir)

    assert summary["drops"]["target_not_in_home"] == 1
    assert summary["unmapped_entity_domains"] == {"sensor": 1}
    assert summary["smallest_home_entities"] >= 1

    cases = {case.utterance: case for case in eval_cases._read_jsonl(out_dir / "cases" / "intents_dev.jsonl")}
    assert cases["turn on the kitchen overhead light"].category == "HassTurnOn"
    assert cases["turn off the living room tv"].category == "HassTurnOff"
    assert "turn off the garage door" not in cases
    assert cases["turn off the living room tv"].provenance["revision"] == "unknown"
    assert summary["cases_per_intent"] == {"HassTurnOff": 1, "HassTurnOn": 1}

    homes_dir = out_dir / "homes"
    shared = json.loads((homes_dir / "intents_dev_fixtures.json").read_text())
    merged = json.loads((homes_dir / "intents_dev_HassTurnOff_merge.json").read_text())
    assert len(merged["entities"]) >= len(shared["entities"])
    assert {"Kitchen", "Office"} <= set(merged["areas"])
    kitchen = [e for e in merged["entities"] if e["entity_id"] == "light.kitchen_light"]
    assert len(kitchen) == 1 and kitchen[0]["area"] == "Office"
    tv = [e for e in merged["entities"] if e["name"] == "Living Room TV"]
    assert len(tv) == 1 and tv[0]["capability"] == "media_players"
    assert all(e["name"] != "Sensor Probe" for e in merged["entities"])


def test_build_intents_dev_git_revision(tmp_path: Path) -> None:
    import subprocess

    intents_root = tmp_path / "intents"
    _seed_tree(intents_root)
    subprocess.run(["git", "init", "-q", str(intents_root)], check=True)
    subprocess.run(
        ["git", "-C", str(intents_root), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         "commit", "-q", "--allow-empty", "-m", "init"],
        check=True,
    )
    head = subprocess.run(
        ["git", "-C", str(intents_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
    ).stdout.strip()
    bids.build(intents_root, tmp_path / "out")
    case = eval_cases._read_jsonl(tmp_path / "out" / "cases" / "intents_dev.jsonl")[0]
    assert case.provenance["revision"] == head


AREA_YAML = """
language: "en"
areas:
  - name: "Kitchen"
tests:
  - sentences:
      - "set the kitchen lights to fifty percent"
    intent:
      name: "HassLightSet"
      slots:
        brightness: 50
        area: "Kitchen"
  - sentences:
      - "pause the living room"
    intent:
      name: "HassMediaPause"
      slots:
        area: "Living Room"
"""

DEVICE_CONTROL_YAML = """
language: "en"
tests:
  - sentences:
      - "mute"
    intent:
      name: "HassMediaPlayerMute"
      slots: {}
  - sentences:
      - "start a timer for five minutes"
    intent:
      name: "HassStartTimer"
      slots:
        minutes: 5
  - sentences:
      - "say hello everyone"
    intent:
      name: "HassBroadcast"
      slots:
        message: "hello everyone"
"""


def test_implied_domain_and_targetless_device_calls(tmp_path: Path) -> None:
    intents_root = tmp_path / "intents"
    _seed_tree(intents_root)
    area_dir = intents_root / "tests" / "en" / "HassLightSet"
    area_dir.mkdir(parents=True)
    (area_dir / "area.yaml").write_text(AREA_YAML)
    device_dir = intents_root / "tests" / "en" / "HassMediaPlayerMute"
    device_dir.mkdir(parents=True)
    (device_dir / "device.yaml").write_text(DEVICE_CONTROL_YAML)
    out_dir = tmp_path / "out"
    summary = bids.build(intents_root, out_dir)

    assert summary["drops"]["needs_device_context"] == 1
    assert summary["calls_with_implied_domain"] == 2
    cases = {case.utterance: case for case in eval_cases._read_jsonl(out_dir / "cases" / "intents_dev.jsonl")}
    assert "mute" not in cases
    assert cases["set the kitchen lights to fifty percent"].expected["calls"] == [{
        "name": "light__HassLightSet",
        "arguments": {"brightness": 50, "area": "Kitchen", "domain": ["light"]},
    }]
    assert cases["pause the living room"].expected["calls"] == [{
        "name": "media_player__HassMediaPause",
        "arguments": {"area": "Living Room", "domain": ["media_player"]},
    }]
    assert cases["start a timer for five minutes"].expected["calls"][0]["name"] == "intent__HassStartTimer"
    assert cases["say hello everyone"].expected["calls"][0]["name"] == "assist_satellite__HassBroadcast"
