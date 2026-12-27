from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path

import pytest

from generators import row_generation
from generators.config import GeneratorConfig
from generators.coverage import row_calls
from generators.deduplication import DuplicateTracker
from generators.capability_registry import is_satellite
from generators.homes import _BRANDS, generate_home, make_entity
from generators.pipeline import run_generation
from generators.scenarios.core import _type_only, _type_only_ask, build_scenario, type_words

TRAINING = Path(__file__).resolve().parents[1]
V26_YAML = TRAINING / "configs" / "generation" / "full_sft_v18_compact_v26.yaml"

SLOTS = [
    ("lights", "turn_on"),
    ("fans", "turn_on"),
    ("switches", "turn_on"),
    ("covers", "open"),
    ("locks", "lock"),
    ("media_players", "turn_on"),
    ("climate", "turn_on"),
    ("vacuums", "start"),
    ("lawn_mowers", "query_state"),
]


def _rows(count: int = 160, **overrides) -> list[dict]:
    config = GeneratorConfig(count=count, seed=9191, stt_noise_rate=0, **overrides)
    tracker = DuplicateTracker()
    rows = []
    for index in range(count):
        capability, operation = SLOTS[index % len(SLOTS)]
        slot = {
            "index": index,
            "robustness": "ordinary",
            "capability": capability,
            "operation": operation,
            "home_size": 64,
        }
        for attempt in range(1, 61):
            row, _ = row_generation.generate_row(
                slot,
                config,
                random.Random(index * 60 + attempt),
                excluded=set(),
                dup_tracker=tracker,
                attempt=attempt,
                rows_remaining=count,
                stt_remaining=0,
                stt_log_remaining=0,
            )
            if row is not None:
                rows.append(row)
                break
    assert len(rows) == count
    return rows


def _utterance(row: dict) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == "user").casefold()


def _type_only_scenarios(count: int = 400) -> list[dict]:
    out = []
    for index in range(count):
        capability, operation = SLOTS[index % len(SLOTS)]
        scenario = build_scenario(
            index=index,
            seed=9191,
            capability=capability,
            operation=operation,
            home_size=64,
            robustness="ordinary",
            targeting="individual",
            type_only_rate=1.0,
        )
        if scenario.get("variant_tag") == "type_only":
            out.append(scenario)
    assert out
    return out


def test_knob_defaults_off_and_range_checked():
    config = GeneratorConfig(count=1)
    assert config.type_only_rate == 0.0
    assert "type_only_rate" not in config.to_dict()
    with pytest.raises(ValueError, match="type_only_rate"):
        GeneratorConfig(count=1, type_only_rate=1.5)


def test_rows_the_knob_does_not_pick_are_identical_to_knob_off():
    assert _rows(40) == _rows(40, type_only_rate=1e-12)


def test_fired_scenarios_have_one_domain_device_and_type_only_phrase():
    scenarios = _type_only_scenarios()
    assert len(scenarios) >= 30
    for scenario in scenarios:
        target = scenario["target_entity"]
        same_domain = [
            entity
            for entity in scenario["home"]["entities"]
            if entity["domain"] == target["domain"] and not is_satellite(entity)
        ]
        assert same_domain == [target]
        phrase = scenario["spoken_targets"][target["name"]]
        assert phrase.startswith("the ")
        assert len(phrase[4:].split()) <= 2
        assert target["area"].casefold() not in phrase.casefold()
        assert len(scenario["expected"]["calls"]) == 1
        assert scenario["expected"]["calls"][0]["arguments"]["name"] == target["name"]


def test_rows_use_type_word_only_and_cover_seven_types():
    rows = [row for row in _rows(360, type_only_rate=1.0) if row["metadata"].get("variant_tag") == "type_only"]
    assert len(rows) >= 20
    caps = Counter()
    for row in rows:
        call = row_calls(row)[0]
        caps[row["metadata"]["operation"], row["metadata"]["capability"]] += 1
        spoken = (row["metadata"].get("spoken_targets") or {}).get(call["arguments"]["name"], "")
        assert spoken.startswith("the ")
        utterance = _utterance(row)
        assert spoken in utterance, utterance
        name_cf = call["arguments"]["name"].casefold()
        assert name_cf not in utterance, utterance
    assert len({cap for _, cap in caps}) >= 7


def test_type_words_singular_and_plural_rules():
    fan = make_entity(name="Kitchen Fan", capability="fans", area="Kitchen", floor="Main Floor", rng=random.Random(0))
    assert type_words(fan) == ("fan",)
    climate = make_entity(name="Living Room Thermostat", capability="climate", area="Living Room", floor="Main Floor", rng=random.Random(0))
    assert type_words(climate) == ("thermostat",)
    gate_lock = make_entity(name="Garden Gate Lock", capability="locks", area="Garden", floor="Main Floor", rng=random.Random(0))
    assert type_words(gate_lock) == ("lock",)
    door_lock = make_entity(name="Front Door Lock", capability="locks", area="Entryway", floor="Main Floor", rng=random.Random(0))
    assert type_words(door_lock) == ("lock", "door")
    light = make_entity(name="Kitchen Light", capability="lights", area="Kitchen", floor="Main Floor", rng=random.Random(0))
    assert type_words(light) == ("light", "lights")
    vacuum = make_entity(name="Roomba", capability="vacuums", area="Kitchen", floor="Main Floor", rng=random.Random(0))
    assert set(type_words(vacuum)) == {"vacuum", "robot vacuum"}
    mower = make_entity(name="Husqvarna", capability="lawn_mowers", area="Garden", floor="Main Floor", rng=random.Random(0))
    assert set(type_words(mower)) == {"mower", "lawn mower"}


def test_gate_lock_never_spoken_as_door():
    lock = make_entity(name="Garden Gate Lock", capability="locks", area="Garden", floor="Main Floor", rng=random.Random(0))
    home = {"entities": [lock]}
    phrase = _type_only(home, lock, "locks", "unlock", 1, 42, 1.0, [lock])
    assert phrase == "the lock"


def test_at_least_forty_percent_of_names_lack_spoken_word():
    scenarios = _type_only_scenarios(900)
    lacking = 0
    for scenario in scenarios:
        target = scenario["target_entity"]
        phrase = scenario["spoken_targets"][target["name"]][4:]
        name_cf = target["name"].casefold()
        if not any(word in name_cf for word in phrase.split()):
            lacking += 1
    assert 0.4 <= lacking / len(scenarios) <= 0.8


def test_type_only_light_phrase_is_never_plural():
    scenarios = _type_only_scenarios(900)
    lights = [scenario for scenario in scenarios if scenario["capability"] == "lights"]
    assert lights
    for scenario in lights:
        target = scenario["target_entity"]
        assert scenario["spoken_targets"][target["name"]] == "the light"


def test_renamed_target_uses_brand_plus_area():
    scenarios = _type_only_scenarios(900)
    renamed = [
        scenario
        for scenario in scenarios
        if any(scenario["target_entity"]["name"].startswith(brand) for brand in _BRANDS.get(scenario["capability"], ()))
    ]
    assert renamed


def test_v26_sample_with_only_this_knob_on_passes_hygiene(tmp_path):
    config = GeneratorConfig.from_yaml(V26_YAML, repo_root=TRAINING.parent)
    config.count = 600
    config.seed = 20261223
    config.output_path = tmp_path / "type_only_sample.jsonl"
    config.manifest_path = tmp_path / "type_only_sample.manifest.json"
    config.type_only_rate = 1.0
    result = run_generation(config)
    assert len(result["rows"]) == 600
    assert result["stats"]["hygiene"]["invalid_rows"] == 0
    assert result["stats"]["hygiene"]["invalid_calls"] == 0

@pytest.mark.parametrize("name,expected", [
    ("Living Room AC", ("ac", "air conditioning", "air conditioner")),
    ("Living Room A/C", ("ac", "air conditioning", "air conditioner")),
    ("Living Room Air Conditioner", ("ac", "air conditioning", "air conditioner")),
    ("Living Room Air Conditioning", ("ac", "air conditioning", "air conditioner")),
    ("Living Room Mini Split", ("ac", "air conditioning", "air conditioner")),
    ("Living Room Split System", ("ac", "air conditioning", "air conditioner")),
    ("Living Room Ductless AC", ("ac", "air conditioning", "air conditioner")),
    ("Ductless Mini Split", ("ac", "air conditioning", "air conditioner")),
    ("Window AC", ("ac", "air conditioning", "air conditioner")),
    ("Living Room Heater", ("heater",)),
    ("Wall Heater", ("heater",)),
    ("Living Room Heating", ("heating",)),
    ("Underfloor Heating", ("heating",)),
    ("Living Room Furnace", ("furnace",)),
    ("Living Room Boiler", ("boiler",)),
    ("Living Room Heat Pump", ("heat pump",)),
    ("Living Room Radiator", ("radiator",)),
    ("Radiator Valve", ("radiator",)),
    ("Living Room Thermostat", ("thermostat",)),
    ("Living Room Climate Control", ("thermostat",)),
    ("Living Room Heat Recovery Unit", ("thermostat",)),
    ("Living Room Backheater", ("thermostat",)),
])
def test_climate_type_words_follow_the_name(name, expected):
    entity = make_entity(name=name, capability="climate", area="Living Room", floor="Main Floor", rng=random.Random(0))
    assert type_words(entity) == expected


def test_generated_air_conditioners_never_get_thermostat_word():
    ac_pattern = re.compile(r"\b(?:ac|a/c|air conditioner|air conditioning|mini split|split|ductless)\b")
    seen = 0
    for index in range(200):
        home = generate_home(index, 64, random.Random(index))
        for entity in home["entities"]:
            if entity["capability"] != "climate" or not ac_pattern.search(entity["name"].casefold()):
                continue
            seen += 1
            assert "thermostat" not in type_words(entity), entity["name"]
    assert seen >= 1


def test_type_only_skips_vacuum_clean_area():
    target = make_entity(name="Living Room Vacuum", capability="vacuums", area="Living Room", floor="Main Floor", rng=random.Random(0))
    other = make_entity(name="Kitchen Vacuum", capability="vacuums", area="Kitchen", floor="Main Floor", rng=random.Random(0))
    home = {"sayso_entity_area": "Bathroom", "entities": [target, other]}
    assert _type_only(home, target, "vacuums", "clean_area", 1, 42, 1.0, [target]) is None
    assert home["entities"] == [target, other]
    assert _type_only_ask(home, target, "vacuums", "clean_area", 1, 42, 1.0, [target]) is None
    assert home["entities"] == [target, other]


