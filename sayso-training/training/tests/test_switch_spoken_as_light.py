from __future__ import annotations

import json
import random
from pathlib import Path

from generators.capability_registry import is_satellite
from generators.config import GeneratorConfig
from generators.deduplication import DuplicateTracker
from generators.homes import generate_home, make_entity
from generators.rendering import scenario_to_spec
from generators.row_generation import generate_row
from generators.scenarios import core
from generators.scenarios.core import (
    SWITCH_SPOKEN_AS_LIGHT_NAMES,
    build_scenario,
    home_areas,
)
from generators.utterances import request_seed_from_spec

TRAINING = Path(__file__).resolve().parents[1]


def _home_with_lights(light_names: tuple[str, ...], seed: int = 1234, index: int = 7) -> dict:
    rng = random.Random(seed)
    home = generate_home(index, 10, rng)
    _areas, floors = home_areas(home)
    area = home["sayso_entity_area"]
    for name in light_names:
        home["entities"].append(
            make_entity(
                name=name,
                capability="lights",
                area=area,
                floor=floors.get(area, "Main Floor"),
                rng=rng,
            )
        )
    return home


def _family_scenarios(operation: str) -> list[dict]:
    scenarios = []
    for index in range(60):
        scenario = build_scenario(
            index=index,
            seed=7,
            capability="switches",
            operation=operation,
            home_size=10,
            family="ordinary",
            switch_spoken_as_light_rate=1.0,
        )
        if scenario["target_entity"]["name"] in SWITCH_SPOKEN_AS_LIGHT_NAMES:
            scenarios.append(scenario)
    return scenarios


def test_default_rate_is_zero_and_never_injects_the_family():
    for index in range(40):
        scenario = build_scenario(
            index=index,
            seed=7,
            capability="switches",
            operation="turn_on",
            home_size=10,
            family="ordinary",
        )
        assert scenario["target_entity"]["name"] not in SWITCH_SPOKEN_AS_LIGHT_NAMES
        assert not scenario.get("spoken_targets")


def test_family_skips_when_every_pool_name_is_taken_by_lights():
    home = _home_with_lights(SWITCH_SPOKEN_AS_LIGHT_NAMES)
    cap_entities = [entity for entity in home["entities"] if entity["capability"] == "switches"]
    assert core._switch_spoken_as_light(home, cap_entities, 3, 99) is None


def test_family_never_reuses_a_name_a_same_named_light_carries():
    for index in range(30):
        home = _home_with_lights(("Garland",), seed=index)
        cap_entities = [entity for entity in home["entities"] if entity["capability"] == "switches"]
        result = core._switch_spoken_as_light(home, cap_entities, index, 99)
        if result is not None:
            entity, _phrase = result
            assert entity["name"] != "Garland"
            assert entity["domain"] == "switch"


def test_turn_on_rows_label_switch_domain_with_light_phrasing():
    scenarios = _family_scenarios("turn_on")
    assert scenarios
    for scenario in scenarios:
        name = scenario["target_entity"]["name"]
        phrase = scenario["spoken_targets"][name]
        assert "light" in phrase.lower()
        assert name.lower() in phrase.lower()
        target = scenario["target_entity"]
        assert target["capability"] == "switches"
        assert target["domain"] == "switch"
        assert not is_satellite(target)
        assert scenario["expected"]["kind"] == "action"
        assert scenario["expected"]["calls"] == [
            {"name": "HassTurnOn", "arguments": {"name": name, "domain": ["switch"]}}
        ]
        utterance = request_seed_from_spec(scenario_to_spec(scenario))
        assert "light" in utterance.lower()
        assert name.lower() in utterance.lower()
        assert not any(
            entity["capability"] == "lights" and entity["name"].casefold() == name.casefold()
            for entity in scenario["home"]["entities"]
        )


def test_every_pool_name_gets_light_phrasing():
    for name in SWITCH_SPOKEN_AS_LIGHT_NAMES:
        others = tuple(other for other in SWITCH_SPOKEN_AS_LIGHT_NAMES if other != name)
        home = _home_with_lights(others)
        cap_entities = [entity for entity in home["entities"] if entity["capability"] == "switches"]
        result = core._switch_spoken_as_light(home, cap_entities, 5, 99)
        assert result is not None
        entity, phrase = result
        assert entity["name"] == name
        assert phrase in (f"the {name} light", f"{name} light", f"the {name} lights", f"{name} lights")
        assert "light" in phrase.lower()


def test_turn_off_rows_keep_switch_gold():
    scenarios = _family_scenarios("turn_off")
    assert scenarios
    for scenario in scenarios:
        name = scenario["target_entity"]["name"]
        assert scenario["expected"]["calls"] == [
            {"name": "HassTurnOff", "arguments": {"name": name, "domain": ["switch"]}}
        ]


def test_family_does_not_inject_into_provided_home():
    home = _home_with_lights(())
    count = len(home["entities"])
    scenario = build_scenario(
        index=1,
        seed=3,
        capability="switches",
        operation="turn_on",
        home_size=10,
        family="ordinary",
        home=home,
        switch_spoken_as_light_rate=1.0,
    )
    assert len(home["entities"]) == count
    assert scenario["target_entity"]["name"] not in SWITCH_SPOKEN_AS_LIGHT_NAMES


def test_steering_moves_ordinary_rows_of_any_capability_to_the_family():
    fired = 0
    for index in range(40):
        scenario = build_scenario(
            index=index,
            seed=7,
            capability="lights",
            operation="turn_on",
            home_size=10,
            family="ordinary",
            switch_spoken_as_light_rate=1.0,
        )
        name = scenario["target_entity"]["name"]
        if name in SWITCH_SPOKEN_AS_LIGHT_NAMES:
            fired += 1
            assert scenario["capability"] == "switches"
            assert scenario["target_entity"]["domain"] == "switch"
            assert scenario["expected"]["calls"] == [
                {"name": "HassTurnOn", "arguments": {"name": name, "domain": ["switch"]}}
            ]
            phrase = scenario["spoken_targets"][name]
            assert "light" in phrase.lower()
            assert name.lower() in phrase.lower()
    assert fired


def test_default_rate_leaves_lights_rows_labelled_as_lights():
    for index in range(20):
        scenario = build_scenario(
            index=index,
            seed=7,
            capability="lights",
            operation="turn_on",
            home_size=10,
            family="ordinary",
        )
        assert scenario["target_entity"]["name"] not in SWITCH_SPOKEN_AS_LIGHT_NAMES
        assert scenario["capability"] == "lights"
        assert not any(name in SWITCH_SPOKEN_AS_LIGHT_NAMES for name in (scenario.get("spoken_targets") or {}))


def test_family_does_not_fire_for_multiple_targeting():
    for index in range(40):
        scenario = build_scenario(
            index=index,
            seed=7,
            capability="switches",
            operation="turn_on",
            home_size=10,
            family="ordinary",
            targeting="multiple",
            switch_spoken_as_light_rate=1.0,
        )
        assert scenario["target_entity"]["name"] not in SWITCH_SPOKEN_AS_LIGHT_NAMES
        assert not any(name in SWITCH_SPOKEN_AS_LIGHT_NAMES for name in (scenario.get("spoken_targets") or {}))


def test_v19_recipe_enables_the_family():
    config = GeneratorConfig.from_yaml(
        TRAINING / "configs" / "generation" / "full_sft_v19.yaml", repo_root=TRAINING.parent
    )
    assert config.switch_spoken_as_light_rate == 0.005


def _row_calls(row: dict) -> list[dict]:
    return [call for message in row["messages"] for call in message.get("tool_calls") or []]


def _row_user_text(row: dict) -> str:
    return " ".join(message["content"] for message in row["messages"] if message["role"] == "user").lower()


def _ordinary_slot(index: int, capability: str = "lights", operation: str = "turn_on") -> dict:
    return {
        "index": index,
        "family": "ordinary",
        "robustness": "ordinary",
        "capability": capability,
        "operation": operation,
        "home_size": 16,
    }


def test_generate_row_steers_ordinary_slots_when_rate_is_full():
    config = GeneratorConfig(count=64, seed=77, switch_spoken_as_light_rate=1.0)
    dup_tracker = DuplicateTracker(near_limit=4)
    fired = 0
    for index in range(12):
        row, reason = generate_row(
            _ordinary_slot(index),
            config,
            random.Random(77 + index),
            excluded=set(),
            dup_tracker=dup_tracker,
        )
        assert reason is None, reason
        assert row is not None
        calls = _row_calls(row)
        assert calls
        arguments = json.loads(calls[0]["function"]["arguments"])
        assert arguments["name"] in SWITCH_SPOKEN_AS_LIGHT_NAMES
        assert arguments["domain"] == ["switch"]
        assert calls[0]["function"]["name"] == "intent__HassTurnOn"
        utterance = _row_user_text(row)
        assert "light" in utterance
        assert arguments["name"].lower() in utterance
        fired += 1
    assert fired == 12


def test_generate_row_default_rate_produces_no_family_rows():
    config = GeneratorConfig(count=64, seed=77)
    dup_tracker = DuplicateTracker(near_limit=4)
    for index in range(12):
        row, reason = generate_row(
            _ordinary_slot(index),
            config,
            random.Random(77 + index),
            excluded=set(),
            dup_tracker=dup_tracker,
        )
        assert reason is None, reason
        assert row is not None
        for call in _row_calls(row):
            arguments = json.loads(call["function"]["arguments"])
            assert arguments.get("name") not in SWITCH_SPOKEN_AS_LIGHT_NAMES


def test_configs_without_the_key_default_to_zero():
    config = GeneratorConfig.from_yaml(
        TRAINING / "configs" / "generation" / "smoke.yaml", repo_root=TRAINING.parent
    )
    assert config.switch_spoken_as_light_rate == 0.0
