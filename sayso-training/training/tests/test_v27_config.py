from __future__ import annotations

from collections import Counter
from pathlib import Path

from generators.config import GeneratorConfig
from generators.coverage import bare_tool_name, row_calls
from generators.pipeline import run_generation
from generators.validation import _static_entities

TRAINING = Path(__file__).resolve().parents[1]
V26_YAML = TRAINING / "configs" / "generation" / "full_sft_v18_compact_v26.yaml"
V27_YAML = TRAINING / "configs" / "generation" / "full_sft_v18_compact_v27.yaml"
SEED = 20261227
COUNT = 2000


def test_v27_config_differs_from_v26_only_in_the_new_knobs_and_paths() -> None:
    v26 = GeneratorConfig.from_yaml(V26_YAML, repo_root=TRAINING.parent)
    v27 = GeneratorConfig.from_yaml(V27_YAML, repo_root=TRAINING.parent)
    assert v27.lock_cover_domain is True
    assert v27.wide_lock_cover_names_rate == 0.5
    assert v27.shared_name_rate == 0.4
    assert v27.type_only_rate == 0.6
    assert v27.type_only_ask_rate == 0.2
    assert "sayso_full_sft_v27_compact_20261227" in v27.output_path.name
    assert v27.manifest_path is not None
    assert "sayso_full_sft_v27_compact_20261227" in v27.manifest_path.name
    assert v27.recipe_path == V27_YAML
    before = v26.to_dict()
    after = v27.to_dict()
    assert set(after) - set(before) == {
        "lock_cover_domain",
        "wide_lock_cover_names_rate",
        "shared_name_rate",
        "type_only_rate",
        "type_only_ask_rate",
    }
    assert set(before) - set(after) == set()
    changed = {key for key in before if key in after and before[key] != after[key]}
    assert changed == {"output_path", "manifest_path", "recipe_path"}


def _system(row: dict) -> str:
    return next(message["content"] for message in row["messages"] if message["role"] == "system")


def _domains_by_name(row: dict) -> dict[str, set[str]]:
    domains: dict[str, set[str]] = {}
    for entry in _static_entities(_system(row)):
        for name in entry["names"]:
            domains.setdefault(name, set()).add(entry["domain"])
    return domains


def _first_domain_by_name(row: dict) -> dict[str, str]:
    return {entry["names"][0]: entry["domain"] for entry in _static_entities(_system(row)) if entry["names"]}


def test_v27_sample_passes_validation_and_exercises_the_new_knobs(tmp_path) -> None:
    config = GeneratorConfig.from_yaml(V27_YAML, repo_root=TRAINING.parent)
    config.count = COUNT
    config.seed = SEED
    config.output_path = tmp_path / "sayso_full_sft_v27_compact_20261227.jsonl"
    config.manifest_path = tmp_path / "sayso_full_sft_v27_compact_20261227.manifest.json"
    result = run_generation(config)
    assert len(result["rows"]) == COUNT
    hygiene = result["stats"]["hygiene"]
    assert hygiene["invalid_rows"] == 0
    assert hygiene["invalid_calls"] == 0
    assert hygiene["contaminated"] == 0
    tags = Counter(row["metadata"].get("variant_tag") for row in result["rows"])
    assert tags["type_only"] >= 1
    assert tags["type_only_ask"] >= 1
    assert tags["type_only"] > tags["type_only_ask"]
    shared_calls = 0
    seen_domains: set[str] = set()
    for row in result["rows"]:
        domains_by_name = _domains_by_name(row)
        first_domain = _first_domain_by_name(row)
        for call in row_calls(row):
            name = call["arguments"].get("name")
            if name and len(domains_by_name.get(name, set())) > 1:
                shared_calls += 1
            if bare_tool_name(call["name"]) not in {"HassTurnOn", "HassTurnOff"} or not name:
                continue
            domain = first_domain.get(name)
            if domain in {"lock", "cover"}:
                seen_domains.add(domain)
                assert call["arguments"].get("domain") == [domain]
    assert shared_calls >= 1
    assert seen_domains == {"lock", "cover"}
