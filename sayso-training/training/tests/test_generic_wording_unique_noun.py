from __future__ import annotations

from generators.rendering import scenario_to_spec
from generators.utterances import apply_generic_wording, request_seed_from_spec

FAN = "Reading Nook Window Fan"
LIGHT = "Hallway Pendant Light"


def _entity(name: str, capability: str, area: str, aliases: tuple[str, ...] = ()) -> dict:
    return {
        "name": name,
        "capability": capability,
        "area": area,
        "aliases": list(aliases),
        "device_class": None,
    }


def _scenario(capability: str, entities: list[dict], intent: dict | None) -> dict:
    target = entities[0]
    return {
        "capability": capability,
        "robustness": "ambiguity",
        "request_intent": intent,
        "expected": {
            "kind": "action",
            "calls": [{"name": "intent__HassTurnOn", "arguments": {"name": target["name"]}}],
        },
        "home": {
            "sayso_entity_area": entities[0]["area"],
            "entities": entities,
        },
    }


def test_single_fan_prefers_generic_noun_when_unique():
    scenario = _scenario(
        "fans",
        [_entity(FAN, "fans", "Reading Nook", aliases=("Window Fan",))],
        {"name": "Window Fan", "area": None},
    )
    spec = scenario_to_spec(scenario)
    apply_generic_wording(spec)
    assert spec["spoken_targets"] == {FAN: "the Reading Nook fan"}
    assert spec["expected"]["calls"][0]["arguments"]["name"] == FAN
    utterance = request_seed_from_spec(spec).casefold()
    assert "the reading nook fan" in utterance
    assert "window fan" not in utterance


def test_two_lights_keep_specific_noun():
    scenario = _scenario(
        "lights",
        [
            _entity(LIGHT, "lights", "Hallway"),
            _entity("Hallway Ceiling Light", "lights", "Hallway"),
        ],
        {"name": "Pendant Light", "area": None},
    )
    spec = scenario_to_spec(scenario)
    apply_generic_wording(spec)
    assert spec["spoken_targets"] == {LIGHT: "the Hallway Pendant Light"}
