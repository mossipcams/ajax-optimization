from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

from generators.piles import WordingPile, load_pile
from generators.utterances import expand_utterance, set_wording_pile
from generators.validation import validate_utterance


def _entry(index: int, template: str, slot: str = "name", op: str = "lights.set_brightness") -> dict:
    return {
        "id": f"value-{index}",
        "op": op,
        "style": "direct",
        "template": template,
        "slot": slot,
        "writer": "writer-model",
        "verify": {"model": "verifier", "op": op, "agree": True},
    }


def _write_pile(tmp_path: Path, entries: list[dict]) -> tuple[Path, str]:
    path = tmp_path / "pile.jsonl"
    data = "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries).encode("utf-8")
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def test_value_template_is_only_chosen_when_value_requested():
    pile = WordingPile([_entry(0, "dial {name} to {value}")])
    rng = random.Random(1)
    assert pile.choose("lights.set_brightness", "name", rng) is None
    chosen = pile.choose("lights.set_brightness", "name", rng, value=True)
    assert chosen is not None and chosen["id"] == "value-0"


def test_render_fills_device_and_value_text():
    pile = WordingPile([_entry(0, "dial {name} to {value}")])
    entry = pile.choose("lights.set_brightness", "name", random.Random(1), value=True)
    assert pile.render(entry, "the kitchen light", "50 percent") == "dial the kitchen light to 50 percent"


def test_plain_templates_ignore_value_text():
    pile = WordingPile([_entry(0, "switch on {name}", op="lights.turn_on")])
    entry = pile.choose("lights.turn_on", "name", random.Random(1))
    assert pile.render(entry, "the kitchen light", "50 percent") == "switch on the kitchen light"


def test_template_missing_declared_slot_is_rejected_at_load(tmp_path: Path):
    path, sha = _write_pile(tmp_path, [_entry(0, "dial the light to {value}")])
    with pytest.raises(ValueError, match="value-0"):
        load_pile(path, sha)


def test_template_missing_area_slot_is_rejected_at_load(tmp_path: Path):
    path, sha = _write_pile(tmp_path, [_entry(0, "dim {name} to {value}", slot="area")])
    with pytest.raises(ValueError, match="lacks its {area} placeholder"):
        load_pile(path, sha)


VALUE_CASES = [
    ("lights.set_brightness", "lights", "set_brightness", "HassLightSet", {"brightness": 50, "domain": ["light"]}, "Kitchen Light", "dial {name} to {value}", "50"),
    ("lights.set_color", "lights", "set_color", "HassLightSet", {"color": "red", "domain": ["light"]}, "Kitchen Light", "make {name} {value}", "red"),
    ("fans.set_speed", "fans", "set_speed", "HassFanSetSpeed", {"percentage": 40, "domain": ["fan"]}, "Bedroom Fan", "crank {name} to {value}", "40"),
    ("climate.set_temperature", "climate", "set_temperature", "HassClimateSetTemperature", {"temperature": 70}, "Hallway Thermostat", "set {name} to {value}", "70"),
    ("media_players.volume_set", "media_players", "volume_set", "HassSetVolume", {"volume_level": 30}, "Living Room Speaker", "bring {name} to {value}", "30"),
    ("covers.set_position", "covers", "set_position", "HassSetPosition", {"position": 25}, "Bedroom Blinds", "move {name} to {value}", "25"),
]


def _value_spec(capability: str, operation: str, call_name: str, arguments: dict, device: str) -> dict:
    full = {"name": device, **arguments}
    return {
        "category": "clean_direct",
        "candidate_id": "value-row-1",
        "capability": capability,
        "operation": operation,
        "expected": {"kind": "action", "calls": [{"name": call_name, "arguments": full}]},
        "target_names": [device],
        "spoken_targets": {},
        "excluded_names": [],
    }


@pytest.fixture
def pile_config(tmp_path: Path):
    def install(entries: list[dict]) -> None:
        path, sha = _write_pile(tmp_path, entries)
        set_wording_pile({"path": str(path), "sha256": sha, "share": 1.0})

    yield install
    set_wording_pile(None)


@pytest.mark.parametrize("op,capability,operation,call_name,arguments,device,template,value_fragment", VALUE_CASES)
def test_value_template_renders_device_and_value_and_validates(
    pile_config, op, capability, operation, call_name, arguments, device, template, value_fragment
):
    pile_config([_entry(0, template, op=op)])
    spec = _value_spec(capability, operation, call_name, arguments, device)
    utterance = expand_utterance(spec)
    assert device.casefold() in utterance.casefold()
    assert value_fragment in utterance
    assert "{" not in utterance and "}" not in utterance
    spec["utterance"] = utterance
    assert validate_utterance(spec) is None


@pytest.mark.parametrize("op,capability,operation,call_name,arguments,device,template,value_fragment", VALUE_CASES)
def test_pile_without_value_templates_matches_unmodified_path(
    pile_config, op, capability, operation, call_name, arguments, device, template, value_fragment
):
    spec = _value_spec(capability, operation, call_name, arguments, device)
    set_wording_pile(None)
    baseline = expand_utterance(dict(spec))
    pile_config([_entry(0, "switch on {name}", op="lights.turn_on")])
    assert expand_utterance(dict(spec)) == baseline


def test_temperature_value_text_is_degrees(pile_config):
    pile_config([_entry(0, "set {name} to {value}", op="climate.set_temperature")])
    utterance = expand_utterance(_value_spec("climate", "set_temperature", "HassClimateSetTemperature", {"temperature": 70}, "Hallway Thermostat"))
    assert utterance.endswith("70 degrees")


def test_set_color_temperature_is_not_a_value_row(pile_config):
    pile_config([_entry(0, "set {name} to {value}", op="lights.set_color_temperature")])
    spec = _value_spec("lights", "set_color_temperature", "HassLightSet", {"temperature": 3000}, "Kitchen Light")
    set_wording_pile(None)
    baseline = expand_utterance(dict(spec))
    pile_config([_entry(0, "set {name} to {value}", op="lights.set_color_temperature")])
    assert expand_utterance(dict(spec)) == baseline
