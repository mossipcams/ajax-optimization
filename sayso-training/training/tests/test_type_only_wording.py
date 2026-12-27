from __future__ import annotations

import random
from pathlib import Path

from generators import row_generation
from generators.config import GeneratorConfig
from generators.deduplication import DuplicateTracker
from generators.homes import _AREAS, _OUTDOOR_AREAS
from generators.pipeline import run_generation
from generators.scenarios.core import build_scenario

TRAINING = Path(__file__).resolve().parents[1]
V26_YAML = TRAINING / "configs" / "generation" / "full_sft_v18_compact_v26.yaml"
V27_YAML = TRAINING / "configs" / "generation" / "full_sft_v18_compact_v27.yaml"

DIVERSITY_SLOTS = [
    ("vacuums", "start"),
    ("vacuums", "return_home"),
    ("lights", "turn_on"),
    ("locks", "lock"),
    ("covers", "open"),
]

ALL_SLOTS = [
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

AREAS = tuple(area.casefold() for area in (*_AREAS, *_OUTDOOR_AREAS))


def _v27_config(tag: str) -> GeneratorConfig:
    config = GeneratorConfig.from_yaml(V27_YAML, repo_root=TRAINING.parent)
    config.count = 10000
    config.seed = 9191
    config.stt_noise_rate = 0.0
    config.stt_log_rate = 0.0
    config.real_home_rate = 0.0
    config.grounding_rate = 0.0
    config.discrimination_rate = 0.0
    config.type_only_rate = 1.0
    config.type_only_ask_rate = 1.0 if tag == "type_only_ask" else 0.0
    return config


def _collect(tag: str, slots: list[tuple[str, str]], wanted: int, base_index: int) -> list[dict]:
    config = _v27_config(tag)
    tracker = DuplicateTracker()
    rows = []
    index = base_index
    while len(rows) < wanted:
        capability, operation = slots[index % len(slots)]
        slot = {
            "index": index,
            "robustness": "ordinary",
            "capability": capability,
            "operation": operation,
            "home_size": 64,
        }
        for attempt in range(1, 31):
            row, _ = row_generation.generate_row(
                slot,
                config,
                random.Random(index * 31 + attempt),
                excluded=set(),
                dup_tracker=tracker,
                attempt=attempt,
                rows_remaining=wanted,
                stt_remaining=0,
                stt_log_remaining=0,
            )
            if row is not None and row["metadata"].get("variant_tag") == tag:
                rows.append(row)
                break
        index += 1
        assert index - base_index < 4000
    return rows


def _utterance(row: dict) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == "user").casefold()


def test_vacuum_start_gives_ask_rows():
    rows = _collect("type_only_ask", [("vacuums", "start")], 3, 7000)
    assert len(rows) == 3


def test_fans_and_switches_give_both_type_only_kinds():
    for capability in ("fans", "switches"):
        tags = set()
        for index in range(500):
            scenario = build_scenario(
                index=index,
                seed=9191,
                capability=capability,
                operation="turn_on",
                home_size=64,
                robustness="ordinary",
                targeting="individual",
                generic_noun_extended_rate=1.0,
                shared_word_disambig_rate=1.0,
                appliance_plug_rate=1.0,
                shared_name_rate=0.4,
                type_only_rate=1.0,
                type_only_ask_rate=1.0,
            )
            if scenario.get("variant_tag") in {"type_only", "type_only_ask"}:
                tags.add(scenario["variant_tag"])
        assert tags == {"type_only", "type_only_ask"}, capability


def test_every_ask_request_uses_type_word_only():
    rows = _collect("type_only_ask", ALL_SLOTS, 30, 20000)
    assert len(rows) == 30
    for row in rows:
        utterance = _utterance(row)
        spoken = row["metadata"].get("spoken_targets") or {}
        assert spoken
        words = {value.removeprefix("the ").strip() for value in spoken.values()}
        assert len(words) == 1
        assert next(iter(words)).casefold() in utterance, utterance
        for name in spoken:
            assert name.casefold() not in utterance, utterance
        for area in AREAS:
            assert area not in utterance, utterance


def test_ask_wording_is_as_diverse_as_action_wording():
    act_rows = _collect("type_only", DIVERSITY_SLOTS, 40, 0)
    ask_rows = _collect("type_only_ask", DIVERSITY_SLOTS, 40, 30000)
    assert len(act_rows) == 40
    assert len(ask_rows) == 40
    act_sentences = {_utterance(row) for row in act_rows}
    ask_sentences = {_utterance(row) for row in ask_rows}
    assert len(ask_sentences) >= 0.6 * len(act_sentences)
    assert len(act_sentences & ask_sentences) >= 3


def _v26_sample(tmp_path: Path, name: str, **overrides) -> list[dict]:
    config = GeneratorConfig.from_yaml(V26_YAML, repo_root=TRAINING.parent)
    config.count = 300
    config.seed = 20261223
    config.output_path = tmp_path / f"{name}.jsonl"
    config.manifest_path = tmp_path / f"{name}.manifest.json"
    for key, value in overrides.items():
        setattr(config, key, value)
    result = run_generation(config)
    assert len(result["rows"]) == 300
    return result["rows"]


def test_zero_rates_are_identical_to_v26_sample(tmp_path):
    assert _v26_sample(tmp_path, "base") == _v26_sample(
        tmp_path, "zeroed", type_only_rate=0.0, type_only_ask_rate=0.0
    )
