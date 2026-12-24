import json
import random
from pathlib import Path

import pytest

from generators import homes, row_generation
from generators.config import GeneratorConfig
from generators.deduplication import DuplicateTracker
from generators.homes import _eval_entity_names, generate_home
from generators.validation import check_fuzzy_eval_overlap

SAYSO_ROOT = Path(__file__).resolve().parents[2]
V25_RECIPE = SAYSO_ROOT / "training" / "configs" / "generation" / "full_sft_v18_compact_v25.yaml"
FLOOR_WORDS = ("Main Floor", "Upstairs", "Basement", "Ground Floor", "Downstairs")
NEW_FLOORS = {"Ground Floor", "Downstairs"}
MAX_ATTEMPTS = 200
SATELLITE_WORDS = ("satellite", "voice")


@pytest.fixture(autouse=True)
def _reset_rate():
    homes.set_floor_word_name_rate(0.0)
    yield
    homes.set_floor_word_name_rate(0.0)


def _homes(rate: float, count: int = 120, holdout: bool | None = None) -> list[dict]:
    homes.set_floor_word_name_rate(rate)
    return [generate_home(index, 32 if index % 2 else 64, random.Random(index), holdout=holdout)
            for index in range(count)]


def _floor_named(entity: dict) -> bool:
    return entity["capability"] in {"vacuums", "fans", "media_players"} and entity["name"].startswith(
        tuple(word + " " for word in FLOOR_WORDS)
    )


def test_knob_defaults_off_and_is_not_serialised():
    config = GeneratorConfig(count=10, seed=1)
    assert config.floor_word_name_rate == 0.0
    assert "floor_word_name_rate" not in config.to_dict()
    assert homes.FLOOR_WORD_NAME_RATE == 0.0


def test_v25_recipe_sets_the_knob():
    config = GeneratorConfig.from_yaml(V25_RECIPE, repo_root=SAYSO_ROOT)
    assert 0.0 < config.floor_word_name_rate <= 1.0
    assert homes.FLOOR_WORD_NAME_RATE == config.floor_word_name_rate
    assert config.to_dict()["floor_word_name_rate"] == config.floor_word_name_rate


def test_out_of_range_rate_is_rejected():
    with pytest.raises(ValueError, match="floor_word_name_rate"):
        GeneratorConfig(count=10, seed=1, floor_word_name_rate=1.5)


def test_knob_off_leaves_homes_unchanged():
    baseline = [generate_home(index, 64, random.Random(index)) for index in range(20)]
    homes.set_floor_word_name_rate(0.0)
    assert baseline == [generate_home(index, 64, random.Random(index)) for index in range(20)]
    for home in baseline:
        assert not set(home["area_floors"].values()) & NEW_FLOORS


def test_knob_on_names_single_devices_after_their_floor():
    kinds = set()
    eval_names = _eval_entity_names()
    seen_floors = set()
    for home in _homes(1.0):
        seen_floors |= set(home["area_floors"].values())
        names = [entity["name"].casefold() for entity in home["entities"]]
        assert len(names) == len(set(names))
        for entity in home["entities"]:
            assert entity["floor"] == home["area_floors"][entity["area"]]
            if not _floor_named(entity) or homes._floor_word_type(entity) is None:
                continue
            if entity["name"].startswith(entity["area"] + " "):
                continue
            assert entity["name"].startswith(entity["floor"] + " ")
            assert entity["name"].casefold() not in eval_names
            assert entity["name"] != "Downstairs Vacuum"
            assert entity["entity_id"].endswith(homes._slug(entity["name"]))
            assert not check_fuzzy_eval_overlap(f"can you start the {entity['name'].casefold()}")
            same_type = [other for other in home["entities"]
                         if homes._floor_word_type(other) == homes._floor_word_type(entity)
                         and not any(word in other["name"].casefold() for word in SATELLITE_WORDS)]
            assert len(same_type) == 1
            kinds.add(homes._floor_word_type(entity))
    assert kinds == {"vacuums", "fans", "speakers"}
    assert NEW_FLOORS <= seen_floors


def test_vacuums_never_take_an_eval_name():
    eval_names = _eval_entity_names()
    vacuums = [entity for home in _homes(1.0, 200) for entity in home["entities"]
               if entity["capability"] == "vacuums"]
    assert {"Ground Floor Vacuum", "Ground Floor Robot Vacuum"} & {entity["name"] for entity in vacuums}
    for entity in vacuums:
        assert entity["name"].casefold() not in eval_names
        assert entity["name"] not in {"Downstairs Vacuum", "Downstairs Robot Vacuum"}


def test_holdout_homes_are_untouched():
    for home in _homes(1.0, 30, holdout=True):
        assert not set(home["area_floors"].values()) & NEW_FLOORS
        assert not any(_floor_named(entity) and entity["capability"] != "media_players"
                       for entity in home["entities"])


def _rows(config: GeneratorConfig, slot: dict, count: int) -> list[dict]:
    tracker = DuplicateTracker()
    rows = []
    for index in range(count):
        for attempt in range(MAX_ATTEMPTS):
            rng = random.Random(config.seed + index * MAX_ATTEMPTS + attempt)
            row, _ = row_generation.generate_row(
                {**slot, "index": index}, config, rng,
                excluded=set(), dup_tracker=tracker, attempt=attempt,
                stt_remaining=config.count, stt_log_remaining=config.count, rows_remaining=config.count,
            )
            if row is not None:
                rows.append(row)
                break
    return rows


def _calls(row: dict) -> list[dict]:
    calls = []
    for message in row["messages"]:
        if message.get("role") == "assistant" and message.get("train_on_turn"):
            for call in message.get("tool_calls") or []:
                raw = call["function"]["arguments"]
                calls.append(json.loads(raw) if isinstance(raw, str) else raw)
    return calls


def test_vacuum_rows_gold_the_floor_word_name_and_floor_rows_use_new_floors():
    config = GeneratorConfig(count=200, seed=2525, stt_noise_rate=0, floor_word_name_rate=1.0)
    slot = {"family": "ordinary", "capability": "vacuums", "operation": "start", "home_size": 32}
    rows = _rows(config, slot, 200)
    named = [args for row in rows for args in _calls(row)
             if str(args.get("name", "")).startswith(tuple(FLOOR_WORDS))]
    floors = {args["floor"] for row in rows for args in _calls(row) if args.get("floor")}
    assert named
    for args in named:
        assert "floor" not in args
        assert args["name"] != "Downstairs Vacuum"
    assert floors & NEW_FLOORS
    for row in rows:
        utterance = next(m["content"] for m in row["messages"] if m["role"] == "user")
        assert not check_fuzzy_eval_overlap(utterance)
