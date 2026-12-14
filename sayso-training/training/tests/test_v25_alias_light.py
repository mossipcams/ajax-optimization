import json
import random
from collections import Counter
from pathlib import Path

from generators import row_generation
from generators.config import GeneratorConfig
from generators.coverage import ACTION, classify_row
from generators.deduplication import DuplicateTracker
from generators.homes import _eval_entity_names
from generators.validation import _static_entities, check_fuzzy_eval_overlap

SAYSO_ROOT = Path(__file__).resolve().parents[2]
V25_RECIPE = SAYSO_ROOT / "training" / "configs" / "generation" / "full_sft_v18_compact_v25.yaml"
MAX_ATTEMPTS = 200
OPERATION_CALLS = {"HassTurnOn": "turn_on", "HassTurnOff": "turn_off", "HassLightSet": "set_brightness"}


def _slot(index: int) -> dict:
    return {
        "index": index,
        "family": "ordinary",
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
                _slot(index), config, rng,
                excluded=set(), dup_tracker=tracker, attempt=attempt,
                stt_remaining=config.count, stt_log_remaining=config.count, rows_remaining=config.count,
            )
            if row is not None:
                rows.append(row)
                break
    return rows


def _config(**overrides) -> GeneratorConfig:
    return GeneratorConfig(count=60, seed=2424, stt_noise_rate=0, unique_reference_rate=1.0, **overrides)


def _unique_rows(count: int, **overrides) -> list[dict]:
    rows = _rows(_config(**overrides), count)
    assert rows
    return [row for row in rows if row["metadata"].get("unique_reference")]


def _alias_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["metadata"]["unique_reference"]["kind"] == "alias"]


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


def _utterance(row: dict) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == "user")


def _words(name: str) -> set[str]:
    return {word for word in name.casefold().split() if word in ("light", "lights")}


def test_knob_defaults_off_and_is_not_serialised():
    config = GeneratorConfig(count=10, seed=1)
    assert config.alias_shared_head_rate == 0.0
    assert "alias_shared_head_rate" not in config.to_dict()


def test_v25_recipe_sets_the_shared_head_knob():
    config = GeneratorConfig.from_yaml(V25_RECIPE, repo_root=SAYSO_ROOT)
    assert 0.0 < config.alias_shared_head_rate <= 1.0
    assert config.to_dict()["alias_shared_head_rate"] == config.alias_shared_head_rate


def test_knob_off_keeps_the_lamp_alias_shape():
    rows = _alias_rows(_unique_rows(150))
    assert rows
    for row in rows:
        assert row["metadata"]["unique_reference"]["reference"].endswith(" lamp")


def test_shared_head_rows_use_a_unique_light_alias_on_a_lamp_target():
    rows = _alias_rows(_unique_rows(240, alias_shared_head_rate=1.0))
    assert len(rows) >= 40
    eval_names = _eval_entity_names()
    for row in rows:
        reference = row["metadata"]["unique_reference"]["reference"]
        assert reference.endswith(" light")
        utterance = _utterance(row)
        assert reference in utterance.casefold()
        assert not check_fuzzy_eval_overlap(utterance)
        target = _target_entry(row)
        canonical = target["names"][0]
        assert canonical.endswith("Lamp")
        assert not _words(canonical)
        assert canonical.casefold() not in eval_names
        holders = [entry for entry in _entries(row) if reference in {name.casefold() for name in entry["names"]}]
        assert holders == [target]
        area = target["areas"][0]
        area_lights = [entry for entry in _entries(row) if entry["domain"] == "light" and area in entry["areas"]]
        siblings = [entry for entry in area_lights if entry is not target]
        assert siblings
        assert any(_words(name) for sibling in siblings for name in sibling["names"])
        for sibling in siblings:
            assert sibling["names"][0].casefold() not in eval_names
        assert classify_row(row)["outcome"] == ACTION
        assert _call(row)["function"]["name"].rsplit("__", 1)[-1] in OPERATION_CALLS
        assert all("did you mean" not in (m.get("content") or "").casefold() for m in row["messages"])


def test_shared_head_rows_cover_every_reference_operation():
    rows = _alias_rows(_unique_rows(240, alias_shared_head_rate=1.0))
    operations = Counter(row["metadata"]["unique_reference"]["operation"] for row in rows)
    assert set(operations) == {"turn_on", "turn_off", "set_brightness"}
    lightset = [row for row in rows if row["metadata"]["unique_reference"]["operation"] == "set_brightness"]
    assert lightset
    for row in lightset:
        assert _call(row)["function"]["name"].rsplit("__", 1)[-1] == "HassLightSet"
        reference = row["metadata"]["unique_reference"]["reference"]
        assert reference in _utterance(row).casefold()


def test_shared_head_knob_keeps_other_kinds_and_clarify_slots_untouched():
    rows = _rows(_config(alias_shared_head_rate=1.0), 150)
    unique_rows = [row for row in rows if row["metadata"].get("unique_reference")]
    kinds = Counter(row["metadata"]["unique_reference"]["kind"] for row in unique_rows)
    assert set(kinds) == {"head_noun", "alias", "exact_name"}
    for row in unique_rows:
        meta = row["metadata"]["unique_reference"]
        if meta["kind"] == "head_noun":
            assert meta["reference"].endswith(" lamp")
        elif meta["kind"] == "exact_name":
            target = _target_entry(row)
            assert meta["reference"] == target["names"][0].casefold()
