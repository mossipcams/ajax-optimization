from __future__ import annotations

import random
from pathlib import Path

import pytest

from generators import homes
from generators.config import GeneratorConfig
from generators.homes import _HOLDOUT_BRANDS, _HOLDOUT_ROLES, _word_tokens, generate_home
from generators.pipeline import run_generation

TRAINING = Path(__file__).resolve().parents[1]
V26_YAML = TRAINING / "configs" / "generation" / "full_sft_v18_compact_v26.yaml"


@pytest.fixture(autouse=True)
def _reset_rate():
    homes.set_wide_lock_cover_names_rate(0.0)
    yield
    homes.set_wide_lock_cover_names_rate(0.0)


def _homes(rate: float, count: int = 200, holdout: bool | None = None) -> list[dict]:
    homes.set_wide_lock_cover_names_rate(rate)
    return [generate_home(index, 64, random.Random(index), holdout=holdout) for index in range(count)]


def _holdout_tokens() -> set[str]:
    tokens: set[str] = set()
    for table in (_HOLDOUT_ROLES, _HOLDOUT_BRANDS):
        for values in table.values():
            for phrase in values:
                tokens.update(_word_tokens(phrase))
    return tokens


def _final_word(name: str) -> str:
    return name.split()[-1].casefold()


def test_knob_defaults_off_and_is_not_serialised():
    config = GeneratorConfig(count=10, seed=1)
    assert config.wide_lock_cover_names_rate == 0.0
    assert "wide_lock_cover_names_rate" not in config.to_dict()
    assert homes.WIDE_LOCK_COVER_NAMES_RATE == 0.0


def test_out_of_range_rate_is_rejected():
    with pytest.raises(ValueError, match="wide_lock_cover_names_rate"):
        GeneratorConfig(count=10, seed=1, wide_lock_cover_names_rate=1.5)


def test_knob_off_leaves_homes_unchanged():
    homes.set_wide_lock_cover_names_rate(0.0)
    baseline = [generate_home(index, 64, random.Random(index)) for index in range(20)]
    homes.set_wide_lock_cover_names_rate(0.0)
    assert baseline == [generate_home(index, 64, random.Random(index)) for index in range(20)]


def test_knob_at_one_varies_final_words_and_matches_device_class():
    cover_finals: set[str] = set()
    lock_finals: set[str] = set()
    distinctive_holdout = {"shutter", "venetian", "roman", "deadbolt", "latch", "keypad"}
    for home in _homes(1.0):
        names = [entity["name"].casefold() for entity in home["entities"]]
        assert len(names) == len(set(names))
        for entity in home["entities"]:
            if entity["capability"] in {"covers", "locks"}:
                lowered_name = entity["name"].casefold()
                holdout_phrases = [*_HOLDOUT_ROLES.get(entity["capability"], ()),
                                   *_HOLDOUT_BRANDS.get(entity["capability"], ())]
                assert not any(phrase.casefold() in lowered_name for phrase in holdout_phrases)
                assert not _word_tokens(entity["name"]) & distinctive_holdout
            if entity["capability"] == "covers":
                cover_finals.add(_final_word(entity["name"]))
                lowered = entity["name"].casefold()
                if lowered.endswith(("curtain", "curtains", "drapes")):
                    assert entity["device_class"] == "curtain"
                elif lowered.endswith(("shade", "shades")):
                    assert entity["device_class"] == "shade"
                elif lowered.endswith(("blind", "blinds")):
                    assert entity["device_class"] == "blind"
                elif lowered.endswith("garage door"):
                    assert entity["device_class"] == "garage"
                elif lowered.endswith("gate"):
                    assert entity["device_class"] == "gate"
                elif lowered.endswith("awning"):
                    assert entity["device_class"] == "awning"
                else:
                    assert False, entity
                for alias in entity.get("aliases", []):
                    assert alias.casefold() != f"{entity['area']} blinds" or lowered.endswith("blinds")
            if entity["capability"] == "locks":
                lock_finals.add(_final_word(entity["name"]))
    assert len(cover_finals) >= 5, cover_finals
    assert len(lock_finals) >= 5, lock_finals


def test_mixed_rate_gives_both_old_and_new_names():
    covers = [entity for home in _homes(0.5) for entity in home["entities"] if entity["capability"] == "covers"]
    locks = [entity for home in _homes(0.5) for entity in home["entities"] if entity["capability"] == "locks"]
    assert any(entity["name"].casefold().endswith("blinds") for entity in covers)
    assert any(not entity["name"].casefold().endswith("blinds") for entity in covers)
    assert any(entity["name"].casefold().endswith("lock") for entity in locks)
    assert any(not entity["name"].casefold().endswith("lock") for entity in locks)


def test_holdout_homes_are_untouched():
    homes.set_wide_lock_cover_names_rate(0.0)
    baseline = [generate_home(index, 64, random.Random(index), holdout=True) for index in range(20)]
    homes.set_wide_lock_cover_names_rate(1.0)
    assert baseline == [generate_home(index, 64, random.Random(index), holdout=True) for index in range(20)]


def test_v26_sample_with_only_this_knob_on_passes_hygiene(tmp_path):
    config = GeneratorConfig.from_yaml(V26_YAML, repo_root=TRAINING.parent)
    config.count = 600
    config.seed = 20261222
    config.output_path = tmp_path / "wide_names_sample.jsonl"
    config.manifest_path = tmp_path / "wide_names_sample.manifest.json"
    config.wide_lock_cover_names_rate = 1.0
    homes.set_wide_lock_cover_names_rate(1.0)
    try:
        result = run_generation(config)
    finally:
        homes.set_wide_lock_cover_names_rate(0.0)
    assert len(result["rows"]) == 600
    assert result["stats"]["hygiene"]["invalid_rows"] == 0
    assert result["stats"]["hygiene"]["invalid_calls"] == 0
