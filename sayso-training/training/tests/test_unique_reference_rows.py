import json
import random
import re
from collections import Counter
from pathlib import Path

from generators import row_generation
from generators.config import GeneratorConfig
from generators.coverage import ACTION, classify_row
from generators.deduplication import DuplicateTracker
from generators.validation import _static_entities

SAYSO_ROOT = Path(__file__).resolve().parents[2]
V23_RECIPE = SAYSO_ROOT / "training" / "configs" / "generation" / "full_sft_v18_compact_v23.yaml"
MAX_ATTEMPTS = 200
OPERATION_CALLS = {"HassTurnOn": "turn_on", "HassTurnOff": "turn_off", "HassLightSet": "set_brightness"}


def _slot(index: int, operation: str = "turn_on", family: str = "ordinary") -> dict:
    return {
        "index": index,
        "family": family,
        "capability": "lights",
        "operation": operation,
        "home_size": 16,
    }


def _rows(config: GeneratorConfig, count: int, *, operation_for=lambda index: "turn_on") -> list[dict]:
    tracker = DuplicateTracker()
    rows = []
    for index in range(count):
        for attempt in range(MAX_ATTEMPTS):
            rng = random.Random(config.seed + index * MAX_ATTEMPTS + attempt)
            row, _ = row_generation.generate_row(
                _slot(index, operation_for(index)), config, rng,
                excluded=set(), dup_tracker=tracker, attempt=attempt,
                stt_remaining=config.count, stt_log_remaining=config.count, rows_remaining=config.count,
            )
            if row is not None:
                rows.append(row)
                break
    return rows


def _config(**overrides) -> GeneratorConfig:
    return GeneratorConfig(count=60, seed=2424, stt_noise_rate=0, unique_reference_rate=1.0, **overrides)


def _unique_rows(count: int = 160) -> list[dict]:
    rows = _rows(_config(), count)
    assert rows
    return [row for row in rows if row["metadata"].get("unique_reference")]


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


def _entries(row: dict) -> tuple[dict, ...]:
    system = next(m["content"] for m in row["messages"] if m["role"] == "system")
    return _static_entities(system)


def _target_entry(row: dict) -> dict:
    name = _arguments(row)["name"]
    return next(entry for entry in _entries(row) if name in entry["names"])


def test_knob_defaults_off_and_is_not_serialised():
    config = GeneratorConfig(count=10, seed=1)
    assert config.unique_reference_rate == 0.0
    assert "unique_reference_rate" not in config.to_dict()
    assert row_generation.is_unique_reference_slot(_slot(0), config) is False


def test_gate_selects_only_ordinary_light_on_and_off_slots():
    config = _config()
    assert row_generation.is_unique_reference_slot(_slot(3, "turn_on"), config) is True
    assert row_generation.is_unique_reference_slot(_slot(3, "turn_off"), config) is True
    assert row_generation.is_unique_reference_slot(_slot(3, "set_brightness"), config) is False
    assert row_generation.is_unique_reference_slot(_slot(3, "turn_on", family="clarify"), config) is False
    media = {**_slot(3), "capability": "media_players", "operation": "turn_on"}
    assert row_generation.is_unique_reference_slot(media, config) is False


def test_knob_off_produces_no_unique_reference_rows():
    rows = _rows(GeneratorConfig(count=60, seed=2424, stt_noise_rate=0), 40)
    assert rows
    assert all("unique_reference" not in row["metadata"] for row in rows)


def test_v23_recipe_turns_knob_on_and_keeps_allocations():
    config = GeneratorConfig.from_yaml(V23_RECIPE, repo_root=SAYSO_ROOT)
    assert config.unique_reference_rate == 0.29
    assert config.allocations["ordinary"] == 0.555
    assert round(sum(config.allocations.values()), 6) == 1.0
    assert config.to_dict()["unique_reference_rate"] == 0.29


def test_unique_rows_are_direct_light_actions_without_clarification():
    rows = _unique_rows()
    assert rows
    for row in rows:
        assert classify_row(row)["outcome"] == ACTION
        assert _call(row)["function"]["name"].rsplit("__", 1)[-1] in OPERATION_CALLS
        assert all("did you mean" not in (m.get("content") or "").casefold() for m in row["messages"])


def test_reference_kinds_and_operations_are_balanced():
    rows = _unique_rows(220)
    kinds = Counter(row["metadata"]["unique_reference"]["kind"] for row in rows)
    ops = Counter(row["metadata"]["unique_reference"]["operation"] for row in rows)
    total = len(rows)
    assert set(kinds) == {"head_noun", "alias", "exact_name"}
    assert all(kinds[kind] * 5 >= total for kind in kinds)
    assert set(ops) == {"turn_on", "turn_off", "set_brightness"}
    assert all(ops[op] * 4 >= total for op in ops)


def test_each_reference_picks_out_exactly_one_light_in_the_home():
    for row in _unique_rows():
        meta = row["metadata"]["unique_reference"]
        reference = meta["reference"]
        utterance = next(m["content"] for m in row["messages"] if m["role"] == "user")
        assert reference in utterance.casefold()
        target = _target_entry(row)
        area = target["areas"][0]
        lights = [entry for entry in _entries(row) if entry["domain"] == "light" and area in entry["areas"]]
        assert len(lights) >= 2
        if meta["kind"] == "head_noun":
            lamp_lights = [entry for entry in lights if any(re.search(r"\blamp\b", n.casefold()) for n in entry["names"])]
            assert lamp_lights == [target]
        elif meta["kind"] == "alias":
            holders = [entry for entry in _entries(row) if reference in {n.casefold() for n in entry["names"]}]
            assert holders == [target]
            assert all(reference not in name.casefold() for other in lights if other is not target for name in other["names"])
        else:
            assert reference == target["names"][0].casefold()
            others = [entry for entry in lights if entry is not target]
            assert others
            assert all(area.casefold() in other["names"][0].casefold() for other in others)


def test_clarify_slots_keep_their_behaviour_with_the_knob_on():
    config = _config()
    tracker = DuplicateTracker()
    rows = []
    for index in range(60):
        slot = {**_slot(index, "turn_on", family="clarify"), "robustness": "ambiguity"}
        for attempt in range(MAX_ATTEMPTS):
            rng = random.Random(config.seed + index * MAX_ATTEMPTS + attempt)
            row, _ = row_generation.generate_row(
                slot, config, rng, excluded=set(), dup_tracker=tracker, attempt=attempt,
                stt_remaining=config.count, stt_log_remaining=config.count, rows_remaining=config.count,
            )
            if row is not None:
                rows.append(row)
                break
    assert rows
    assert all("unique_reference" not in row["metadata"] for row in rows)
    assert all(row["metadata"].get("family") == "clarify" for row in rows)
