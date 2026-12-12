import random
from pathlib import Path

from generators import row_generation
from generators.config import GeneratorConfig
from generators.coverage import ABSENCE, classify_row
from generators.deduplication import DuplicateTracker

REPO_ROOT = Path(__file__).resolve().parents[1]
SAYSO_ROOT = Path(__file__).resolve().parents[2]
V23_RECIPE = REPO_ROOT / "configs" / "generation" / "full_sft_v18_compact_v23.yaml"
BATCH1_RECIPE = REPO_ROOT / "configs" / "generation" / "full_sft_v18_compact_batch1.yaml"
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


def _rows(config: GeneratorConfig, count: int, *, seed_offset: int = 0) -> list[dict]:
    tracker = DuplicateTracker()
    rows = []
    for index in range(count):
        for attempt in range(MAX_ATTEMPTS):
            rng = random.Random(config.seed + (index + seed_offset) * MAX_ATTEMPTS + attempt)
            row, reason = row_generation.generate_row(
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


def _absent_config() -> GeneratorConfig:
    return GeneratorConfig(count=60, seed=2323, stt_noise_rate=0, absent_device_rate=1.0)


def test_knob_defaults_off_and_is_not_serialised():
    config = GeneratorConfig(count=10, seed=1)
    assert config.absent_device_rate == 0.0
    assert "absent_device_rate" not in config.to_dict()
    assert row_generation.is_absent_device_slot(_absent_slot(0), config) is False


def test_knob_off_keeps_absence_slots_on_existing_families():
    config = GeneratorConfig(count=10, seed=1, stt_noise_rate=0)
    tracker = DuplicateTracker()
    for index in range(20):
        for attempt in range(MAX_ATTEMPTS):
            rng = random.Random(index * MAX_ATTEMPTS + attempt)
            row, _ = row_generation.generate_row(
                _absent_slot(index), config, rng,
                excluded=set(), dup_tracker=tracker, attempt=attempt,
                stt_remaining=config.count, stt_log_remaining=config.count, rows_remaining=config.count,
            )
            if row is not None:
                assert all(m.get("content") != REPLY for m in row["messages"])
                break


def test_v23_config_loads_knob_and_keeps_batch1_otherwise():
    v23 = GeneratorConfig.from_yaml(V23_RECIPE, repo_root=SAYSO_ROOT)
    batch1 = GeneratorConfig.from_yaml(BATCH1_RECIPE, repo_root=SAYSO_ROOT)
    assert v23.prompt_format == "compact_area"
    assert v23.absent_device_rate == 0.75
    assert batch1.absent_device_rate == 0.0
    assert v23.absent_device_type_share == 0.5
    assert batch1.absent_device_type_share == 0.0
    assert v23.allocations["absence"] == 0.04
    assert batch1.allocations["absence"] == 0.01
    assert v23.allocations["ordinary"] == 0.555
    assert round(sum(v23.allocations.values()), 6) == round(sum(batch1.allocations.values()), 6)
    v23_dict = v23.to_dict()
    batch1_dict = batch1.to_dict()
    for key in ("output_path", "manifest_path", "recipe_path", "prompt_format"):
        v23_dict.pop(key)
        batch1_dict.pop(key)
    assert v23_dict.pop("absent_device_rate") == 0.75
    assert v23_dict.pop("absent_device_type_share") == 0.5
    assert v23_dict.pop("unique_reference_rate") == 0.29
    assert v23_dict.pop("prefix_named_timer_rate") == 0.41
    assert v23_dict.pop("allocations") != batch1_dict.pop("allocations")
    assert v23_dict == batch1_dict


def test_absent_rows_are_text_only_denials():
    rows = _rows(_absent_config(), 40)
    assert rows
    for row in rows:
        assistant = [m for m in row["messages"] if m.get("role") == "assistant" and m.get("train_on_turn")]
        assert len(assistant) == 1
        assert assistant[0]["content"] == REPLY
        assert not assistant[0].get("tool_calls")
        assert row["metadata"]["no_action_reason"] == "device_not_exposed"
        assert classify_row(row)["outcome"] == ABSENCE


def test_absent_rows_mix_on_off_and_settings_and_near_miss():
    rows = _rows(_absent_config(), 80)
    texts = [next(m["content"] for m in row["messages"] if m.get("role") == "user") for row in rows]
    lowered = [text.casefold() for text in texts]
    assert any("brightness" in t or "dim" in t or "speed" in t or "volume" in t for t in lowered)
    assert any(t.startswith(("turn", "switch", "power", "could you")) for t in lowered)
    near = sum(1 for row in rows if row["metadata"]["unavailable"]["near_miss"])
    assert near * 2 >= len(rows)


def test_absent_device_is_not_an_exposed_entity():
    for row in _rows(_absent_config(), 30):
        name = row["metadata"]["unavailable"]["name"]
        system = next(m["content"] for m in row["messages"] if m.get("role") == "system")
        assert name not in system
        assert name.casefold() not in system.casefold()
