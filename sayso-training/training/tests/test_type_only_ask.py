from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pytest

from generators import row_generation
from generators.config import GeneratorConfig
from generators.coverage import row_calls
from generators.deduplication import DuplicateTracker
from generators.capability_registry import is_satellite
from generators.homes import make_entity
from generators.pipeline import run_generation
from generators.scenarios.core import _type_only_ask, build_scenario, type_words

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


def _ask_scenarios(count: int = 900, **overrides) -> list[dict]:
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
            type_only_ask_rate=1.0,
            **overrides,
        )
        if scenario.get("variant_tag") == "type_only_ask":
            out.append(scenario)
    assert out
    return out


def test_ask_knob_defaults_off_and_range_checked():
    config = GeneratorConfig(count=1)
    assert config.type_only_ask_rate == 0.0
    assert "type_only_ask_rate" not in config.to_dict()
    with pytest.raises(ValueError, match="type_only_ask_rate"):
        GeneratorConfig(count=1, type_only_ask_rate=1.5)


def test_ask_rows_with_tiny_rate_equal_rows_with_knob_off():
    assert _rows(40) == _rows(40, type_only_ask_rate=1e-12)


def test_ask_scenarios_have_two_same_domain_devices_in_distinct_non_satellite_rooms():
    out = _ask_scenarios()
    assert len(out) >= 20
    for scenario in out:
        home = scenario["home"]
        candidates = scenario["type_only_candidates"]
        assert len(candidates) == 2
        assert len(set(candidates)) == 2
        assert scenario["expected"]["kind"] == "no_action"
        assert scenario["expected"]["response"] == "clarify"
        assert scenario["expected"]["candidates"] == candidates
        by_name = {entity["name"]: entity for entity in home["entities"]}
        chosen = [by_name[name] for name in candidates]
        assert all(entity["domain"] == chosen[0]["domain"] for entity in chosen)
        assert len({entity["area"] for entity in chosen}) == 2
        satellite_area = (home.get("sayso_entity_area") or "").casefold()
        assert all(entity["area"].casefold() != satellite_area for entity in chosen)
        assert all(not is_satellite(entity) for entity in chosen)
        same_domain = [
            entity for entity in home["entities"]
            if entity["domain"] == chosen[0]["domain"] and not is_satellite(entity)
        ]
        assert {entity["name"] for entity in same_domain} == set(candidates)
        phrase = scenario["spoken_targets"][scenario["target_entity"]["name"]]
        assert phrase.startswith("the ")
        assert len(phrase[4:].split()) <= 2
        assert all(entity["area"].casefold() not in phrase.casefold() for entity in chosen)
        for entity in chosen:
            assert all(
                name.casefold() != phrase[4:].casefold()
                for name in [entity["name"], *entity.get("aliases", [])]
            )


def test_ask_scenarios_cover_all_nine_types_and_both_devices_fit_spoken_word():
    out = _ask_scenarios()
    assert {scenario["capability"] for scenario in out} == {
        "lights", "fans", "switches", "covers", "locks",
        "media_players", "climate", "vacuums", "lawn_mowers",
    }
    for scenario in out:
        word = scenario["spoken_targets"][scenario["target_entity"]["name"]][4:]
        by_name = {entity["name"]: entity for entity in scenario["home"]["entities"]}
        for name in scenario["type_only_candidates"]:
            assert word in type_words(by_name[name]), (scenario["capability"], word, name)


def test_tv_and_speaker_pair_is_never_the_ask_pair():
    for first_name, first_area, second_name, second_area in (
        ("Living Room TV", "Living Room", "Kitchen Speaker", "Kitchen"),
        ("Kitchen Speaker", "Kitchen", "Living Room TV", "Living Room"),
    ):
        target = make_entity(
            name=first_name, capability="media_players", area=first_area,
            floor="Main Floor", rng=random.Random(0),
        )
        other = make_entity(
            name=second_name, capability="media_players", area=second_area,
            floor="Main Floor", rng=random.Random(0),
        )
        home = {"sayso_entity_area": "Bathroom", "entities": [target, other]}
        result = _type_only_ask(home, target, "media_players", "turn_on", 1, 42, 1.0, [target])
        assert result is None or second_name not in result[1]


def test_vacuums_give_ask_rows():
    out = [
        scenario for scenario in _ask_scenarios()
        if scenario["capability"] == "vacuums"
    ]
    assert out


def test_satellite_devices_stay_in_ask_homes():
    target = make_entity(
        name="Living Room TV", capability="media_players", area="Living Room",
        floor="Main Floor", rng=random.Random(0),
    )
    other = make_entity(
        name="Kitchen TV", capability="media_players", area="Kitchen",
        floor="Main Floor", rng=random.Random(0),
    )
    satellite = make_entity(
        name="Bathroom Satellite", capability="media_players", area="Bathroom",
        floor="Main Floor", rng=random.Random(0),
    )
    home = {"sayso_entity_area": "Bathroom", "entities": [target, other, satellite]}
    result = _type_only_ask(home, target, "media_players", "turn_on", 1, 42, 1.0, [target])
    assert result is not None
    assert satellite in home["entities"]


def test_ask_rows_clarify_without_naming_room_or_device():
    rows = [
        row for row in _rows(360, type_only_ask_rate=1.0)
        if row["metadata"].get("variant_tag") == "type_only_ask"
    ]
    assert len(rows) >= 20
    assert len({row["metadata"]["capability"] for row in rows}) >= 6
    for row in rows:
        assert row_calls(row) == []
        assert row["metadata"]["no_action_reason"] == "clarify"
        assert len(row["metadata"]["spoken_targets"]) >= 2
        utterance = _utterance(row)
        spoken = next(iter(row["metadata"]["spoken_targets"].values()))
        assert spoken in utterance, utterance
        for candidate in row["metadata"]["spoken_targets"]:
            assert candidate.casefold() not in utterance, utterance
        reply = row["messages"][-1]["content"]
        assert reply.startswith("Did you mean "), reply
        assert " or " in reply, reply
        for name in row["metadata"]["spoken_targets"]:
            assert name in reply


def test_v26_sample_with_both_knobs_on_passes_hygiene_and_contains_both_kinds(tmp_path):
    config = GeneratorConfig.from_yaml(V26_YAML, repo_root=TRAINING.parent)
    config.count = 600
    config.seed = 20261223
    config.output_path = tmp_path / "type_only_ask_sample.jsonl"
    config.manifest_path = tmp_path / "type_only_ask_sample.manifest.json"
    config.type_only_rate = 0.5
    config.type_only_ask_rate = 0.5
    result = run_generation(config)
    assert len(result["rows"]) == 600
    assert result["stats"]["hygiene"]["invalid_rows"] == 0
    assert result["stats"]["hygiene"]["invalid_calls"] == 0
    tags = Counter(row["metadata"].get("variant_tag") for row in result["rows"])
    assert tags["type_only"] >= 1
    assert tags["type_only_ask"] >= 1
