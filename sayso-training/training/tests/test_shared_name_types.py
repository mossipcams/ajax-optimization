from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import pytest

from generators import row_generation
from generators.config import GeneratorConfig
from generators.coverage import row_calls
from generators.deduplication import DuplicateTracker
from generators.homes import make_entity
from generators.pipeline import run_generation
from generators.scenarios.core import _shared_name_spoken, build_scenario, type_words
from generators.tools import set_lock_cover_domain
from generators.validation import _static_entities

TRAINING = Path(__file__).resolve().parents[1]
V26_YAML = TRAINING / "configs" / "generation" / "full_sft_v18_compact_v26.yaml"

ROW_COUNT = 160
MAX_ATTEMPTS = 60

DOMAIN_BY_CAP = {
    "lights": "light",
    "fans": "fan",
    "switches": "switch",
    "covers": "cover",
    "locks": "lock",
    "media_players": "media_player",
    "climate": "climate",
}

SLOTS = [
    ("lights", "turn_on"),
    ("fans", "turn_on"),
    ("switches", "turn_on"),
    ("covers", "open"),
    ("locks", "lock"),
    ("media_players", "turn_on"),
    ("climate", "turn_on"),
]


@pytest.fixture(autouse=True)
def _restore_lock_cover_domain():
    set_lock_cover_domain(False)
    yield
    set_lock_cover_domain(False)


def _rows(count: int = ROW_COUNT, **overrides) -> list[dict]:
    overrides.setdefault("lock_cover_domain", True)
    set_lock_cover_domain(bool(overrides.get("lock_cover_domain")))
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
        for attempt in range(MAX_ATTEMPTS):
            row, _ = row_generation.generate_row(
                slot,
                config,
                random.Random(index * MAX_ATTEMPTS + attempt),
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


def _scenario_shared_names(scenario: dict) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for entity in scenario["home"]["entities"]:
        grouped[entity["name"]].add(entity["domain"])
    return {name: domains for name, domains in grouped.items() if len(domains) > 1}


def _row_has_shared_name(row: dict) -> bool:
    system = next(m["content"] for m in row["messages"] if m["role"] == "system")
    grouped: dict[str, set[str]] = defaultdict(set)
    for entry in _static_entities(system):
        grouped[entry["names"][0]].add(entry["domain"])
    return any(len(domains) > 1 for domains in grouped.values())


def _shared_scenarios(count: int = 400) -> list[dict]:
    set_lock_cover_domain(True)
    out: list[dict] = []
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
            shared_name_rate=1.0,
        )
        if _scenario_shared_names(scenario):
            out.append(scenario)
    assert out
    return out


def test_knob_defaults_off_and_requires_lock_cover_domain():
    config = GeneratorConfig(count=1)
    assert config.shared_name_rate == 0.0
    assert "shared_name_rate" not in config.to_dict()
    with pytest.raises(ValueError, match="shared_name_rate requires lock_cover_domain"):
        GeneratorConfig(count=1, shared_name_rate=0.5)
    with pytest.raises(ValueError, match="shared_name_rate"):
        GeneratorConfig(count=1, shared_name_rate=1.5, lock_cover_domain=True)


def test_rows_the_knob_does_not_pick_are_identical_to_knob_off():
    assert _rows(40) == _rows(40, shared_name_rate=1e-12)


def test_shared_rows_cover_four_target_types_and_calls_use_domain():
    scenarios = _shared_scenarios()
    assert len(scenarios) >= 80
    caps_seen: set[str] = set()
    for scenario in scenarios:
        capability = scenario["capability"]
        caps_seen.add(capability)
        calls = scenario["expected"]["calls"]
        assert len(calls) == 1
        call = calls[0]
        assert "domain" in call["arguments"]
        assert call["arguments"]["domain"] == [DOMAIN_BY_CAP[capability]]
        name = call["arguments"]["name"]
        assert len(_scenario_shared_names(scenario)[name]) >= 2
    assert len(caps_seen) >= 4


def test_turn_on_off_utterances_name_the_target_type():
    rows = _rows(shared_name_rate=1.0)
    for row in rows:
        operation = row["metadata"]["operation"]
        if operation not in {"turn_on", "turn_off"} or not _row_has_shared_name(row):
            continue
        call = row_calls(row)[0]
        name = call["arguments"]["name"]
        spoken = (row["metadata"].get("spoken_targets") or {}).get(name, "").casefold()
        assert spoken
        utterance = _utterance(row)
        assert spoken in utterance, utterance


def test_shared_scenario_speaker_type_word_in_phrase():
    for scenario in _shared_scenarios(900):
        if not _scenario_shared_names(scenario):
            continue
        target = scenario["target_entity"]
        if target.get("device_class") != "speaker" or scenario["capability"] != "media_players":
            continue
        phrase = scenario["spoken_targets"][target["name"]].casefold()
        assert "speaker" in phrase
        return
    pytest.fail("no shared-name media_player speaker scenario")


def test_shared_name_spoken_curtain_type_word():
    curtain = make_entity(
        name="Living Room Curtains",
        capability="covers",
        area="Living Room",
        floor="Main Floor",
        rng=random.Random(3),
        device_class="curtain",
    )
    phrase = _shared_name_spoken("Bay Window", curtain, "open", random.Random(9))
    assert phrase
    lowered = phrase.casefold()
    assert "curtain" in lowered or "curtains" in lowered


def test_type_words_cover_speaker_and_curtain():
    speaker = make_entity(
        name="Living Room Sonos",
        capability="media_players",
        area="Living Room",
        floor="Main Floor",
        rng=random.Random(0),
        device_class="speaker",
    )
    assert "speaker" in type_words(speaker)
    assert "tv" not in type_words(speaker)
    curtain = make_entity(
        name="Living Room Curtains",
        capability="covers",
        area="Living Room",
        floor="Main Floor",
        rng=random.Random(0),
        device_class="curtain",
    )
    curtain_words = {w.casefold() for w in type_words(curtain)}
    assert "curtain" in curtain_words or "curtains" in curtain_words
    assert "blind" not in curtain_words


def test_shared_names_fit_the_room_not_other_rooms():
    living = {
        "Living Room", "Family Room", "Den", "Lounge", "Media Room", "Home Theater",
        "Games Room", "Bonus Room", "Sunroom", "Reading Nook", "Music Room",
    }
    scenarios = _shared_scenarios(600)
    for scenario in scenarios:
        room_names_cf = {name.casefold() for name in (scenario["home"].get("areas") or [])}
        target = scenario["target_entity"]
        shared = target["name"]
        area = target["area"]
        shared_cf = shared.casefold()
        if shared_cf in room_names_cf and shared_cf != area.casefold():
            pytest.fail(f"shared name {shared!r} is another room, not {area!r}")
        if area == "Office" and shared_cf == "office":
            assert shared == "Office"
        if shared in {"Reading Corner", "Bay Window", "Fireplace"}:
            assert area in living


def test_target_entity_wins_in_home_entity_order():
    for scenario in _shared_scenarios(250):
        target = scenario["target_entity"]
        name = target["name"]
        matches = [entity for entity in scenario["home"]["entities"] if entity["name"] == name]
        assert len(matches) >= 2
        assert matches[-1] is target


def test_v26_sample_with_only_this_knob_on_passes_hygiene(tmp_path):
    config = GeneratorConfig.from_yaml(V26_YAML, repo_root=TRAINING.parent)
    config.count = 600
    config.seed = 20261223
    config.output_path = tmp_path / "shared_name_sample.jsonl"
    config.manifest_path = tmp_path / "shared_name_sample.manifest.json"
    config.lock_cover_domain = True
    config.shared_name_rate = 1.0
    set_lock_cover_domain(True)
    try:
        result = run_generation(config)
    finally:
        set_lock_cover_domain(False)
    assert len(result["rows"]) == 600
    assert result["stats"]["hygiene"]["invalid_rows"] == 0
    assert result["stats"]["hygiene"]["invalid_calls"] == 0