from __future__ import annotations

import random
from pathlib import Path

from generators import row_generation
from generators.config import GeneratorConfig
from generators.context_rows import _ABSENT_DEVICE_TYPE_GROUPS, ABSENT_DEVICE_TYPE_ROOM_SHARE
from generators.coverage import ABSENCE, classify_row
from generators.deduplication import DuplicateTracker
from generators.homes import _ENTITY_TEMPLATES, _ROLES, generate_home
from generators.pipeline import enforce_hygiene
from generators.scenarios.core import _APPLIANCE_PLUG_NOUNS

SAYSO_ROOT = Path(__file__).resolve().parents[2]
V23_RECIPE = SAYSO_ROOT / "training" / "configs" / "generation" / "full_sft_v18_compact_v23.yaml"
REPLY = "I can't find that device. It may not be exposed to me."
MAX_ATTEMPTS = 200


def _absent_slot(index: int) -> dict:
    return {
        "index": index,
        "family": "absence",
        "capability": "lights",
        "operation": "turn_on",
        "home_size": 16,
    }


def _rows(config: GeneratorConfig, count: int) -> list[dict]:
    tracker = DuplicateTracker()
    rows = []
    for index in range(count):
        for attempt in range(MAX_ATTEMPTS):
            rng = random.Random(config.seed + index * MAX_ATTEMPTS + attempt)
            row, _ = row_generation.generate_row(
                _absent_slot(index), config, rng,
                excluded=set(), dup_tracker=tracker, attempt=attempt,
                stt_remaining=config.count, stt_log_remaining=config.count, rows_remaining=config.count,
            )
            if row is not None:
                rows.append(row)
                break
        else:
            raise AssertionError(f"no accepted row for slot {index}")
    return rows


def _type_config() -> GeneratorConfig:
    return GeneratorConfig(
        count=60, seed=2424, stt_noise_rate=0, absent_device_rate=1.0, absent_device_type_share=1.0,
    )


def _type_nouns() -> list[str]:
    return [noun for nouns, _, _ in _ABSENT_DEVICE_TYPE_GROUPS for noun in nouns]


def test_type_knob_defaults_off_and_is_not_serialised():
    config = GeneratorConfig(count=10, seed=1)
    assert config.absent_device_type_share == 0.0
    assert "absent_device_type_share" not in config.to_dict()


def test_type_knob_serialises_when_set():
    config = GeneratorConfig(count=10, seed=1, absent_device_type_share=0.5)
    assert config.to_dict()["absent_device_type_share"] == 0.5


def test_v23_recipe_sets_type_share():
    config = GeneratorConfig.from_yaml(V23_RECIPE, repo_root=SAYSO_ROOT)
    assert config.absent_device_type_share == 0.5


def test_type_list_is_broad_and_unexposed():
    nouns = _type_nouns()
    assert len(nouns) >= 30
    assert len(set(nouns)) == len(nouns)
    exposed = {
        str(text).casefold()
        for index in range(60)
        for entity in generate_home(index, 16, random.Random(index), bare_name_rate=0.35)["entities"]
        for text in [entity["name"], *entity.get("aliases", [])]
    }
    exposed |= {str(name).casefold() for names in _ROLES.values() for name in names}
    exposed |= {str(noun).casefold() for noun, *_ in _ENTITY_TEMPLATES.values()}
    exposed |= {str(noun).casefold() for noun in _APPLIANCE_PLUG_NOUNS}
    for noun in nouns:
        assert not any(noun in name for name in exposed), noun


def test_type_rows_are_text_only_denials():
    rows = _rows(_type_config(), 40)
    assert rows
    for row in rows:
        assistant = [m for m in row["messages"] if m.get("role") == "assistant" and m.get("train_on_turn")]
        assert len(assistant) == 1
        assert assistant[0]["content"] == REPLY
        assert not assistant[0].get("tool_calls")
        assert row["metadata"]["no_action_reason"] == "device_not_exposed"
        assert classify_row(row)["outcome"] == ABSENCE


def test_type_rows_name_the_device_type_and_target_convention():
    rows = _rows(_type_config(), 60)
    nouns = _type_nouns()
    for row in rows:
        name = row["metadata"]["unavailable"]["name"]
        user = next(m["content"] for m in row["messages"] if m.get("role") == "user")
        assert name.casefold() in user.casefold()
        area = row["metadata"]["unavailable"]["area"]
        assert any(name.casefold().endswith(noun) for noun in nouns)
        assert area is None or name.startswith(area)


def test_type_rows_mix_rooms_and_near_miss_homes():
    rows = _rows(_type_config(), 60)
    with_room = sum(1 for row in rows if row["metadata"]["unavailable"]["area"])
    near = sum(1 for row in rows if row["metadata"]["unavailable"]["near_miss"])
    assert with_room > 0
    assert with_room < len(rows)
    assert near * 3 >= len(rows)
    assert ABSENT_DEVICE_TYPE_ROOM_SHARE < 0.5


def test_type_rows_are_not_exposed_entities():
    for row in _rows(_type_config(), 30):
        name = row["metadata"]["unavailable"]["name"]
        system = next(m["content"] for m in row["messages"] if m.get("role") == "system")
        assert name not in system
        assert name.casefold() not in system.casefold()


def test_type_rows_pass_dataset_hygiene_gate():
    rows = _rows(_type_config(), 40)
    stats = enforce_hygiene(rows, len(rows), require_datetime=False)
    assert stats["invalid_rows"] == 0
    assert stats["invalid_calls"] == 0
    assert stats["contaminated"] == 0
    assert stats["conflict_rate"] == 0.0
