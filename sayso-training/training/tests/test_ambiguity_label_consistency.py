from __future__ import annotations

from generators.rendering import scenario_to_spec
from generators.utterances import apply_generic_wording

PENDANT = "Hallway Pendant Light"


def _entity(name: str, capability: str, area: str = "Living Room", aliases: tuple[str, ...] = ()) -> dict:
    return {
        "name": name,
        "capability": capability,
        "area": area,
        "aliases": list(aliases),
        "device_class": None,
    }


def _pendant_scenario() -> dict:
    return {
        "capability": "lights",
        "robustness": "ambiguity",
        "request_intent": {"name": "Pendant Light", "area": None},
        "expected": {
            "kind": "action",
            "calls": [{"name": "intent__HassTurnOn", "arguments": {"name": PENDANT}}],
        },
        "home": {
            "sayso_entity_area": "Hallway",
            "entities": [_entity(PENDANT, "lights", area="Hallway"), _entity("Hallway Ceiling Light", "lights", area="Hallway")],
        },
    }


def test_scenario_to_spec_keeps_request_intent():
    spec = scenario_to_spec(_pendant_scenario())
    assert spec.get("request_intent") == {"name": "Pendant Light", "area": None}


def test_generic_wording_keeps_specific_noun_from_request_intent():
    spec = scenario_to_spec(_pendant_scenario())
    apply_generic_wording(spec)
    assert spec["spoken_targets"] == {PENDANT: "the Hallway Pendant Light"}
