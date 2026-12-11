import json
import random
import re
from collections import Counter
from pathlib import Path

from generators import row_generation
from generators.config import GeneratorConfig
from generators.coverage import ACTION, classify_row
from generators.deduplication import DuplicateTracker
from generators.homes import _TIMER_NAMES
from generators.stt_noise import _int_to_words

SAYSO_ROOT = Path(__file__).resolve().parents[2]
V23_RECIPE = SAYSO_ROOT / "training" / "configs" / "generation" / "full_sft_v18_compact_v23.yaml"
MAX_ATTEMPTS = 200
NAMES = {name.removesuffix(" Timer").casefold() for name in _TIMER_NAMES}
UTTERANCE = re.compile(
    r"^(?:start|set|can you start|could you set) (?P<article>an?) (?P<number>\d+|[a-z]+(?: [a-z]+)?) "
    r"(?P<unit>second|minute|hour) (?P<name>[a-z ]+?) timer$"
)


def _slot(index: int) -> dict:
    return {
        "index": index,
        "family": "ordinary",
        "capability": "timers",
        "operation": "start",
        "home_size": 16,
    }


def _config(**overrides) -> GeneratorConfig:
    return GeneratorConfig(count=60, seed=2525, stt_noise_rate=0, prefix_named_timer_rate=1.0, **overrides)


def _rows(config: GeneratorConfig, count: int) -> list[dict]:
    tracker = DuplicateTracker()
    rows = []
    for index in range(count):
        for attempt in range(MAX_ATTEMPTS):
            rng = random.Random(config.seed + index * MAX_ATTEMPTS + attempt)
            row, _ = row_generation.generate_row(
                _slot(index), config, rng,
                excluded=set(), dup_tracker=tracker, attempt=attempt,
                stt_remaining=config.count, stt_log_remaining=config.count, rows_remaining=config.count,
            )
            if row is not None:
                rows.append(row)
                break
    return rows


def _prefix_rows(count: int = 240) -> list[dict]:
    rows = _rows(_config(), count)
    assert rows
    return [row for row in rows if "prefix_named_timer" in row["metadata"]]


def _utterance(row: dict) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == "user")


def _call(row: dict) -> dict:
    return next(
        call for message in row["messages"] if message.get("role") == "assistant" and message.get("train_on_turn")
        for call in (message.get("tool_calls") or [])
    )


def _arguments(row: dict) -> dict:
    raw = _call(row)["function"]["arguments"]
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def test_knob_defaults_off_and_is_not_serialised():
    config = GeneratorConfig(count=10, seed=1)
    assert config.prefix_named_timer_rate == 0.0
    assert "prefix_named_timer_rate" not in config.to_dict()
    assert row_generation.is_prefix_named_timer_slot(_slot(0), config) is False


def test_gate_selects_only_ordinary_timer_start_slots():
    config = _config()
    assert row_generation.is_prefix_named_timer_slot(_slot(3), config) is True
    assert row_generation.is_prefix_named_timer_slot({**_slot(3), "operation": "cancel"}, config) is False
    assert row_generation.is_prefix_named_timer_slot({**_slot(3), "family": "clarify"}, config) is False
    lights = {**_slot(3), "capability": "lights", "operation": "turn_on"}
    assert row_generation.is_prefix_named_timer_slot(lights, config) is False


def test_knob_off_produces_no_prefix_rows():
    rows = _rows(GeneratorConfig(count=60, seed=2525, stt_noise_rate=0), 40)
    assert rows
    assert all("prefix_named_timer" not in row["metadata"] for row in rows)


def test_v23_recipe_sets_rate_and_keeps_allocations():
    config = GeneratorConfig.from_yaml(V23_RECIPE, repo_root=SAYSO_ROOT)
    assert config.prefix_named_timer_rate == 0.41
    assert config.allocations["ordinary"] == 0.555
    assert round(sum(config.allocations.values()), 6) == 1.0
    assert config.to_dict()["prefix_named_timer_rate"] == 0.41


def test_rows_are_start_timer_actions_with_the_name_before_timer():
    rows = _prefix_rows()
    for row in rows:
        assert classify_row(row)["outcome"] == ACTION
        assert _call(row)["function"]["name"].rsplit("__", 1)[-1] == "HassStartTimer"
        match = UTTERANCE.match(_utterance(row).casefold())
        assert match, _utterance(row)
        assert match.group("name") == row["metadata"]["prefix_named_timer"]["name"]
        assert match.group("name") in NAMES


def test_gold_arguments_match_the_spoken_duration_and_name():
    for row in _prefix_rows():
        arguments = _arguments(row)
        assert set(arguments) - {"name"} <= {"seconds", "minutes", "hours"}
        assert len(set(arguments) - {"name"}) == 1
        assert arguments["name"] == row["metadata"]["prefix_named_timer"]["name"]
        match = UTTERANCE.match(_utterance(row).casefold())
        key = next(k for k in arguments if k != "name")
        value = arguments[key]
        assert match.group("unit") == key[:-1]
        assert match.group("number") in {str(value), _int_to_words(value)}
        assert match.group("article") == ("an" if _int_to_words(value).startswith(("a", "e", "i", "o", "u")) else "a")


def test_seconds_share_and_unit_mix():
    rows = _prefix_rows(300)
    units = Counter(next(k for k in _arguments(row) if k != "name") for row in rows)
    total = len(rows)
    assert units["seconds"] * 10 >= total * 4
    assert units["minutes"] > 0
    assert units["hours"] > 0


def test_digits_and_words_are_about_half_each():
    rows = _prefix_rows(300)
    numbers = Counter(
        "digits" if UTTERANCE.match(_utterance(row).casefold()).group("number").isdigit() else "words"
        for row in rows
    )
    total = len(rows)
    assert numbers["digits"] * 10 >= total * 3
    assert numbers["words"] * 10 >= total * 3


def test_names_come_from_the_generator_timer_list():
    rows = _prefix_rows(200)
    assert {row["metadata"]["prefix_named_timer"]["name"] for row in rows} <= NAMES
