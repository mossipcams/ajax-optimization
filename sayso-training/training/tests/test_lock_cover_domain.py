from __future__ import annotations

import random
from pathlib import Path

import pytest

from generators.config import GeneratorConfig
from generators.coverage import bare_tool_name, row_calls
from generators.pipeline import run_generation
from generators.tools import build_call_for_operation, set_lock_cover_domain
from generators.validation import _static_entities

TRAINING = Path(__file__).resolve().parents[1]
V26_YAML = TRAINING / "configs" / "generation" / "full_sft_v18_compact_v26.yaml"


@pytest.fixture(autouse=True)
def _restore_lock_cover_domain():
    set_lock_cover_domain(False)
    yield
    set_lock_cover_domain(False)


def _call(capability: str, operation: str, name: str, domain: str) -> dict:
    entity = {"name": name, "domain": domain, "capability": capability}
    return build_call_for_operation(entity, capability, operation, random.Random(42))


@pytest.mark.parametrize(
    ("capability", "operation", "name", "domain", "tool"),
    [
        ("locks", "lock", "Front Door Lock", "lock", "HassTurnOn"),
        ("locks", "unlock", "Front Door Lock", "lock", "HassTurnOff"),
        ("covers", "open", "Living Room Blinds", "cover", "HassTurnOn"),
        ("covers", "close", "Living Room Blinds", "cover", "HassTurnOff"),
        ("covers", "set_position", "Living Room Blinds", "cover", "HassSetPosition"),
    ],
)
def test_knob_off_leaves_lock_and_cover_calls_without_domain(capability, operation, name, domain, tool):
    set_lock_cover_domain(False)
    call = _call(capability, operation, name, domain)
    assert call["name"] == tool
    assert call["arguments"]["name"] == name
    assert "domain" not in call["arguments"]
    assert "device_class" not in call["arguments"]


@pytest.mark.parametrize(
    ("capability", "operation", "name", "domain", "tool"),
    [
        ("locks", "lock", "Front Door Lock", "lock", "HassTurnOn"),
        ("locks", "unlock", "Front Door Lock", "lock", "HassTurnOff"),
        ("covers", "open", "Living Room Blinds", "cover", "HassTurnOn"),
        ("covers", "close", "Living Room Blinds", "cover", "HassTurnOff"),
        ("covers", "set_position", "Living Room Blinds", "cover", "HassSetPosition"),
    ],
)
def test_knob_on_adds_domain_to_lock_and_cover_calls(capability, operation, name, domain, tool):
    set_lock_cover_domain(True)
    call = _call(capability, operation, name, domain)
    assert call["name"] == tool
    assert call["arguments"]["name"] == name
    assert call["arguments"]["domain"] == [domain]
    assert "device_class" not in call["arguments"]


def test_knob_defaults_off_and_is_not_serialised():
    config = GeneratorConfig(count=10, seed=1)
    assert config.lock_cover_domain is False
    assert "lock_cover_domain" not in config.to_dict()


def test_knob_on_is_serialised_only_when_true():
    config = GeneratorConfig(count=10, seed=1, lock_cover_domain=True)
    assert config.lock_cover_domain is True
    assert config.to_dict()["lock_cover_domain"] is True


def test_yaml_generation_section_loads_lock_cover_domain(tmp_path):
    text = V26_YAML.read_text(encoding="utf-8").replace(
        "  lock_light_pair_rate: 0.6\n",
        "  lock_light_pair_rate: 0.6\n  lock_cover_domain: true\n",
    )
    assert "lock_cover_domain: true" in text
    path = tmp_path / "generation.yaml"
    path.write_text(text, encoding="utf-8")
    config = GeneratorConfig.from_yaml(path, repo_root=TRAINING.parent)
    assert config.lock_cover_domain is True
    assert config.to_dict()["lock_cover_domain"] is True


def test_yaml_without_knob_defaults_lock_cover_domain_off():
    config = GeneratorConfig.from_yaml(V26_YAML, repo_root=TRAINING.parent)
    assert config.lock_cover_domain is False
    assert "lock_cover_domain" not in config.to_dict()


def _row_domains(row: dict) -> dict[str, str]:
    system = next(message["content"] for message in row["messages"] if message["role"] == "system")
    return {entry["names"][0]: entry["domain"] for entry in _static_entities(system) if entry["names"]}


def test_v26_sample_with_knob_on_gives_named_lock_and_cover_calls_a_domain(tmp_path):
    config = GeneratorConfig.from_yaml(V26_YAML, repo_root=TRAINING.parent)
    config.count = 600
    config.seed = 20261222
    config.lock_cover_domain = True
    set_lock_cover_domain(True)
    config.output_path = tmp_path / "sayso_lock_cover_domain.jsonl"
    config.manifest_path = tmp_path / "sayso_lock_cover_domain.manifest.json"
    result = run_generation(config)
    assert len(result["rows"]) == 600
    assert result["stats"]["hygiene"]["invalid_rows"] == 0
    seen: set[str] = set()
    for row in result["rows"]:
        domains = _row_domains(row)
        for call in row_calls(row):
            if bare_tool_name(call["name"]) not in {"HassTurnOn", "HassTurnOff", "HassSetPosition"}:
                continue
            name = call["arguments"].get("name")
            if not name:
                continue
            domain = domains.get(name)
            if domain in {"lock", "cover"}:
                seen.add(domain)
                assert call["arguments"].get("domain") == [domain]
                assert "device_class" not in call["arguments"]
    assert seen == {"lock", "cover"}
