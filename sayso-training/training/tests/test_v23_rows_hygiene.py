from __future__ import annotations

import random
from pathlib import Path

from generators import row_generation
from generators.config import GeneratorConfig
from generators.deduplication import DuplicateTracker
from generators.pipeline import enforce_hygiene

SAYSO_ROOT = Path(__file__).resolve().parents[2]
MAX_ATTEMPTS = 200


def _slot(index: int, *, family: str, capability: str, operation: str) -> dict:
    return {
        "index": index,
        "family": family,
        "capability": capability,
        "operation": operation,
        "home_size": 16,
    }


def _config() -> GeneratorConfig:
    return GeneratorConfig(
        count=30,
        seed=7373,
        stt_noise_rate=0,
        absent_device_rate=1.0,
        unique_reference_rate=1.0,
        prefix_named_timer_rate=1.0,
    )


def _rows(config: GeneratorConfig, slots: list[dict]) -> list[dict]:
    tracker = DuplicateTracker()
    rows: list[dict] = []
    for index, slot in enumerate(slots):
        for attempt in range(MAX_ATTEMPTS):
            rng = random.Random(config.seed + index * MAX_ATTEMPTS + attempt)
            row, _ = row_generation.generate_row(
                slot, config, rng,
                excluded=set(), dup_tracker=tracker, attempt=attempt,
                stt_remaining=config.count, stt_log_remaining=config.count, rows_remaining=config.count,
            )
            if row is not None:
                rows.append(row)
                break
        else:
            raise AssertionError(f"no accepted row for slot {slot}")
    return rows


def _v23_rows() -> list[dict]:
    config = _config()
    absent = [
        _slot(index, family="absence", capability="lights", operation="turn_on")
        for index in range(4)
    ]
    unique = [
        _slot(index, family="ordinary", capability="lights", operation=operation)
        for index in range(4)
        for operation in ("turn_on", "turn_off")
    ]
    timers = [
        _slot(index, family="ordinary", capability="timers", operation="start")
        for index in range(4)
    ]
    return _rows(config, absent + unique + timers)


def test_v23_family_rows_pass_dataset_hygiene_gate():
    rows = _v23_rows()
    assert len(rows) == 16
    stats = enforce_hygiene(rows, len(rows), require_datetime=False)
    assert stats["invalid_rows"] == 0
    assert stats["invalid_calls"] == 0
    assert stats["contaminated"] == 0
    assert stats["conflict_rate"] == 0.0