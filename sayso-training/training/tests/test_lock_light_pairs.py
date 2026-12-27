import random
from collections import Counter

import pytest

from generators import row_generation
from generators.config import GeneratorConfig
from generators.coverage import row_calls
from generators.deduplication import DuplicateTracker
from generators.homes import make_entity
from generators.scenarios.core import _short_lock_phrase
from generators.validation import _static_entities

ROW_COUNT = 120
MAX_ATTEMPTS = 60


def _rows(count: int = ROW_COUNT, **overrides) -> list[dict]:
    config = GeneratorConfig(count=count, seed=2626, stt_noise_rate=0, **overrides)
    tracker = DuplicateTracker()
    rows = []
    for index in range(count):
        slot = {
            "index": index, "family": "multi_action", "robustness": "multi_action",
            "capability": "lights", "operation": "turn_on", "home_size": 64,
        }
        for attempt in range(MAX_ATTEMPTS):
            row, _ = row_generation.generate_row(
                slot, config, random.Random(index * MAX_ATTEMPTS + attempt),
                excluded=set(), dup_tracker=tracker, attempt=attempt, rows_remaining=count,
                stt_remaining=0, stt_log_remaining=0,
            )
            if row is not None:
                rows.append(row)
                break
    assert len(rows) == count
    return rows


def _utterance(row: dict) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == "user").casefold()


def _domains(row: dict) -> dict[str, str]:
    system = next(m["content"] for m in row["messages"] if m["role"] == "system")
    return {entry["names"][0]: entry["domain"] for entry in _static_entities(system) if entry["names"]}


def _split(row: dict) -> tuple[dict, dict, bool]:
    calls = row_calls(row)
    domains = _domains(row)
    assert sorted(domains[call["arguments"]["name"]] for call in calls) == ["light", "lock"]
    lock_first = domains[calls[0]["arguments"]["name"]] == "lock"
    lock, light = calls if lock_first else reversed(calls)
    return lock, light, lock_first


def _spoken_lock(row: dict, lock_name: str) -> str:
    return row["metadata"]["spoken_targets"].get(lock_name, lock_name).casefold()


@pytest.fixture(scope="module")
def pair_rows() -> list[dict]:
    return _rows(lock_light_pair_rate=1.0)


def test_knob_defaults_off_and_is_validated():
    config = GeneratorConfig(count=1)
    assert config.lock_light_pair_rate == 0.0
    assert "lock_light_pair_rate" not in config.to_dict()
    assert GeneratorConfig(count=1, lock_light_pair_rate=0.4).to_dict()["lock_light_pair_rate"] == 0.4
    with pytest.raises(ValueError, match="lock_light_pair_rate"):
        GeneratorConfig(count=1, lock_light_pair_rate=1.5)


def test_rows_the_knob_does_not_pick_are_identical_to_knob_off():
    assert _rows(40) == _rows(40, lock_light_pair_rate=1e-12)


def test_partial_rate_converts_about_that_share():
    rows = _rows(lock_light_pair_rate=0.5)
    pairs = [
        row for row in rows
        if sorted(_domains(row).get(call["arguments"].get("name"), "") for call in row_calls(row)) == ["light", "lock"]
    ]
    assert 0.35 <= len(pairs) / len(rows) <= 0.65


def test_each_row_is_one_lock_call_and_one_light_call(pair_rows):
    for row in pair_rows:
        lock, light, _ = _split(row)
        for call in (lock, light):
            assert call["name"].endswith(("HassTurnOn", "HassTurnOff"))
        assert set(lock["arguments"]) == {"name"}
        assert light["arguments"] == {"name": light["arguments"]["name"], "domain": ["light"]}


def test_call_order_matches_spoken_order_and_both_orders_occur(pair_rows):
    lock_first_rows = 0
    for row in pair_rows:
        lock, light, lock_first = _split(row)
        text = _utterance(row)
        lock_at = text.index(_spoken_lock(row, lock["arguments"]["name"]))
        light_name = light["arguments"]["name"]
        light_at = text.index(row["metadata"]["spoken_targets"].get(light_name, light_name).casefold())
        assert (lock_at < light_at) == lock_first, text
        lock_first_rows += lock_first
    assert 0.35 <= lock_first_rows / len(pair_rows) <= 0.65


def test_lock_and_light_operations_vary_independently(pair_rows):
    combinations = Counter()
    for row in pair_rows:
        lock, light, _ = _split(row)
        text = _utterance(row)
        assert ("unlock" in text) == lock["name"].endswith("HassTurnOff"), text
        combinations[lock["name"].endswith("HassTurnOn"), light["name"].endswith("HassTurnOn")] += 1
    assert len(combinations) == 4
    assert min(combinations.values()) >= len(pair_rows) * 0.12


def test_most_locks_are_spoken_short_while_the_call_keeps_the_full_name(pair_rows):
    short = 0
    for row in pair_rows:
        lock, light, _ = _split(row)
        name = lock["arguments"]["name"]
        assert set(row["metadata"]["expected_target_names"]) == {name, light["arguments"]["name"]}
        spoken = _spoken_lock(row, name)
        if spoken != name.casefold():
            assert spoken.removeprefix("the ") == name.casefold().removesuffix(" lock")
            assert name.casefold() not in _utterance(row)
            short += 1
    assert short / len(pair_rows) > 0.6


def _entity(name: str, capability: str, area: str) -> dict:
    return make_entity(name=name, capability=capability, area=area, floor="Main Floor", rng=random.Random(0), aliases=[])


@pytest.mark.parametrize(
    ("lock_name", "operation", "other", "expected"),
    [
        ("Front Entrance Lock", "lock", ("Desk Lamp", "lights", "Office"), "the Front Entrance"),
        ("Zeynep's Rear Door Lock", "lock", ("Desk Lamp", "lights", "Office"), "Zeynep's Rear Door"),
        ("Front Entrance Lock", "lock", ("Front Entrance Light", "lights", "Foyer"), None),
        ("Garage Door Lock", "lock", ("Side Door Lock", "locks", "Garage"), None),
        ("Garage Lock", "lock", ("Desk Lamp", "lights", "Garage"), None),
        ("Smart Deadbolt", "lock", ("Desk Lamp", "lights", "Office"), None),
        ("Foyer Front Door Lock", "unlock", ("Desk Lamp", "lights", "Office"), "the Foyer Front Door"),
        ("Front Entrance Lock", "unlock", ("Desk Lamp", "lights", "Office"), None),
    ],
)
def test_short_lock_name_only_when_unambiguous(lock_name, operation, other, expected):
    lock = _entity(lock_name, "locks", "Foyer")
    home = {"entities": [lock, _entity(*other)], "sayso_entity_area": "Foyer"}
    assert _short_lock_phrase(home, lock, operation) == expected
