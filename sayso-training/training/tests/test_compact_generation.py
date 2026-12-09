from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from compact_format import compact_training_row
from homellm_format import homellm_training_row
from generators.config import GeneratorConfig
from generators.context import (
    compact_home,
    compact_system_prompt,
    emit_compact_row,
    prompt_contract,
    serialize_context,
    set_prompt_format,
    system_prompt,
)
from generators.pipeline import run_build, run_generation
from generators.rendering import render_example, scenario_to_spec
from generators.scenarios import build_scenario
from generators.validation import (
    _static_entities,
    gate_areas,
    gate_offered_tools,
    validate_emitted_row,
)
from sayso_contract import compact_prompt

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
V18 = ROOT / "configs" / "generation" / "full_sft_v18.yaml"
V18_COMPACT = ROOT / "configs" / "generation" / "full_sft_v18_compact.yaml"

FIXTURE_HOME = {
    "home_id": "fixture",
    "size": 5,
    "areas": ["Kitchen", "Hallway"],
    "entities": [
        {
            "name": "Kitchen Counter Lights",
            "domain": "light",
            "area": "Kitchen",
            "aliases": ["kitchen lights"],
            "state": "on",
            "attributes": {},
        },
        {
            "name": "Bob's Lamp",
            "domain": "light",
            "area": None,
            "aliases": [],
            "state": "off",
            "attributes": {},
        },
        {
            "name": "Hallway Fan",
            "domain": "fan",
            "area": "Hallway",
            "aliases": [],
            "state": "off",
            "attributes": {},
        },
        {
            "name": "Movie Night",
            "domain": "script",
            "area": None,
            "aliases": [],
            "state": "off",
            "attributes": {},
        },
        {
            "name": "Work Calendar",
            "domain": "calendar",
            "area": None,
            "aliases": [],
            "state": "on",
            "attributes": {},
        },
    ],
    "context_entities": [
        {"name": "Front Door", "domain": "lock", "area": "Hallway", "state": "locked", "attributes": {}},
    ],
}

EXPECTED_COMPACT_HOME = {
    "entities": [
        {
            "name": "Kitchen Counter Lights",
            "domain": "light",
            "area": "Kitchen",
            "aliases": ["kitchen lights"],
        },
        {
            "name": "Bob's Lamp",
            "domain": "light",
            "area": None,
            "aliases": [],
        },
        {
            "name": "Hallway Fan",
            "domain": "fan",
            "area": "Hallway",
            "aliases": [],
        },
        {
            "name": "Front Door",
            "domain": "lock",
            "area": "Hallway",
            "aliases": [],
        },
    ]
}

UTTERANCE = "turn on the kitchen lights"


def _manual_row(system: str, calls: list[dict] | None = None, tools: list[dict] | None = None) -> dict:
    messages = [
        {"role": "system", "content": system, "train_on_turn": False},
        {"role": "user", "content": UTTERANCE, "train_on_turn": False},
    ]
    if calls:
        messages.append({"role": "assistant", "content": "", "train_on_turn": True, "tool_calls": calls})
    return {"messages": messages, "tools": tools or [], "metadata": {"contract": "compact_v2"}}


def _call(name: str, arguments: dict) -> dict:
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def test_compact_home_matches_eval_construction():
    assert compact_home(FIXTURE_HOME) == EXPECTED_COMPACT_HOME
    names = [entity["name"] for entity in EXPECTED_COMPACT_HOME["entities"]]
    assert names == [
        "Kitchen Counter Lights",
        "Bob's Lamp",
        "Hallway Fan",
        "Front Door",
    ]
    assert "Movie Night" not in names
    assert "Work Calendar" not in names


def test_compact_system_prompt_is_compact_prompt_render():
    set_prompt_format("compact")
    prompt = compact_system_prompt(FIXTURE_HOME, UTTERANCE)
    expected = compact_prompt.render_system_prompt(
        compact_home(FIXTURE_HOME),
        compact_prompt.current_date_line(datetime(2026, 1, 1, 12, 0)),
    )
    assert prompt == expected
    assert prompt.startswith("You are 'Al', a helpful AI Assistant that controls the devices in a house.")
    assert "Area context:" not in prompt


def test_compact_device_lines_cover_aliases_no_area_and_exclusions():
    set_prompt_format("compact")
    lines = compact_system_prompt(FIXTURE_HOME, UTTERANCE).split("\n")
    assert "light.bob_s_lamp 'Bob's Lamp' = unknown" in lines
    assert "## Area: Hallway" in lines
    assert "fan.hallway_fan 'Hallway Fan' = unknown;" in lines
    assert "lock.front_door 'Front Door' = unknown;" in lines
    assert "## Area: Kitchen" in lines
    assert "light.kitchen_counter_lights 'Kitchen Counter Lights' = unknown;" in lines
    assert "light.kitchen_counter_lights 'kitchen lights' = unknown;" in lines
    text = "\n".join(lines)
    assert "Movie Night" not in text
    assert "Work Calendar" not in text
    assert "Static Context" not in text


def test_sayso_default_prompt_is_unchanged():
    assert prompt_contract() == "production_v3"
    prompt = system_prompt(FIXTURE_HOME, UTTERANCE)
    assert prompt == serialize_context(FIXTURE_HOME, UTTERANCE)
    assert "Static Context: An overview of the areas and the devices in this smart home:" in prompt


def test_self_alias_is_kept_as_the_eval_builds_it():
    home = {
        "entities": [
            {"name": "Desk Lamp", "domain": "light", "area": "Office", "aliases": ["Desk Lamp", "reading lamp"]},
        ],
        "context_entities": [],
    }
    set_prompt_format("compact")
    lines = compact_system_prompt(home, "turn on the desk lamp").split("\n")
    assert "light.desk_lamp 'Desk Lamp' = unknown;" in lines
    assert "light.desk_lamp 'reading lamp' = unknown;" in lines


def test_compact_static_entities_parse_from_structured_render():
    set_prompt_format("compact")
    entries = {tuple(entry["names"]): entry for entry in _static_entities(compact_system_prompt(FIXTURE_HOME, UTTERANCE))}
    kitchen = entries[("Kitchen Counter Lights", "kitchen lights")]
    assert kitchen["domain"] == "light"
    assert kitchen["areas"] == ["Kitchen"]
    lamp = entries[("Bob's Lamp",)]
    assert lamp["areas"] == []
    assert entries[("Front Door",)]["domain"] == "lock"


def test_compact_gates_reject_unknown_area_and_unoffered_tool():
    set_prompt_format("compact")
    system = compact_system_prompt(FIXTURE_HOME, UTTERANCE)
    assert gate_areas(_manual_row(system, [_call("HassTurnOn", {"area": "Kitchen"})])) is None
    assert gate_areas(_manual_row(system, [_call("HassTurnOn", {"area": "Garage"})])) == "unknown_area"
    assert gate_offered_tools(_manual_row(system, [_call("HassTurnOn", {})])) == "unoffered_tool"
    offered = [{"type": "function", "function": {"name": "HassTurnOn", "parameters": {}}}]
    assert gate_offered_tools(_manual_row(system, [_call("HassTurnOn", {})], offered)) is None


HASS_TURN_ON_TOOL = {
    "type": "function",
    "function": {"name": "HassTurnOn", "parameters": {"type": "object", "properties": {}}},
}


def test_emitted_row_gate_rejects_namespaced_and_unknown_tools():
    set_prompt_format("compact")
    system = compact_system_prompt(FIXTURE_HOME, UTTERANCE)
    good = _manual_row(system, [_call("HassTurnOn", {"name": "Bob's Lamp"})], [HASS_TURN_ON_TOOL])
    good["messages"].append({"role": "tool", "content": json.dumps({"result": "ok"}), "tool_call_id": "call_1"})
    assert validate_emitted_row(good) is None
    namespaced = _manual_row(system, [_call("intent__HassTurnOn", {"name": "Bob's Lamp"})])
    assert validate_emitted_row(namespaced) == "compact_call_not_allowed"
    leaked = _manual_row(system, [_call("HassTurnOn", {"name": "Bob's Lamp"})], [HASS_TURN_ON_TOOL])
    leaked["messages"].append({"role": "tool", "content": "intent__HassTurnOn ok", "tool_call_id": "call_1"})
    assert validate_emitted_row(leaked) == "compact_namespaced_tool_name"
    sayso_metadata = _manual_row(system)
    sayso_metadata["metadata"] = {"contract": "production_v3"}
    assert validate_emitted_row(sayso_metadata) == "compact_contract_metadata"
    static_context = _manual_row(system.replace("Devices:", "Static Context:"))
    assert validate_emitted_row(static_context) == "compact_device_list_missing"
    no_tail = _manual_row(system.rsplit("\nUser instruction:", 1)[0])
    assert validate_emitted_row(no_tail) == "compact_prompt_tail_missing"


def _named_spec(capability: str, operation: str, template: str) -> dict:
    for index in range(200):
        spec = scenario_to_spec(
            build_scenario(index=index, seed=20261208, capability=capability, operation=operation, home_size=12)
        )
        calls = spec["expected"].get("calls") or []
        name = (calls[0].get("arguments") or {}).get("name") if calls else None
        if name:
            spec["utterance"] = template.format(name=name)
            return spec
    raise AssertionError(f"no named {capability}.{operation} scenario in 200 indexes")


@pytest.mark.parametrize(
    ("capability", "operation", "template"),
    [
        ("lights", "turn_on", "Turn on the {name}."),
        ("timers", "start", "Start the {name} timer."),
        ("switches", "turn_off", "Turn off the {name}."),
    ],
)
def test_compact_rows_match_sayso_rows_rendered_from_same_scenario(capability, operation, template):
    set_prompt_format("sayso")
    sayso_row = render_example(_named_spec(capability, operation, template))
    set_prompt_format("compact")
    compact_row = render_example(_named_spec(capability, operation, template))
    assert compact_row == sayso_row
    emitted = emit_compact_row(sayso_row)
    assert emitted["metadata"]["contract"] == "compact_v2"
    converted = compact_training_row(sayso_row)
    assert emitted["messages"][1:] == converted["messages"][1:]
    assert emitted["tools"] == converted["tools"]
    assert validate_emitted_row(emitted) is None
    spec = _named_spec(capability, operation, template)
    assert emitted["messages"][0]["content"] == compact_prompt.render_system_prompt(
        compact_home(spec["home"]),
        compact_prompt.current_date_line(datetime(2026, 1, 1, 12, 0)),
    )


def test_gate_accepts_compact_rows_from_generator():
    set_prompt_format("compact")
    row = emit_compact_row(render_example(_named_spec("lights", "turn_on", "Turn on the {name}.")))
    assert gate_offered_tools(row) is None
    assert gate_areas(row) is None
    system_lines = row["messages"][0]["content"].split("\n")
    assert "Devices:" in system_lines


def test_v18_compact_config_is_v18_with_only_prompt_format_changed():
    v18 = yaml.safe_load(V18.read_text(encoding="utf-8"))
    compact = yaml.safe_load(V18_COMPACT.read_text(encoding="utf-8"))
    assert compact.pop("prompt_format") == "compact"
    assert "prompt_format" not in v18
    for key in ("output", "manifest"):
        v18.pop(key)
        compact.pop(key)
    assert compact == v18


def test_generator_config_reads_prompt_format():
    assert GeneratorConfig.from_yaml(V18_COMPACT, repo_root=REPO).prompt_format == "compact"
    assert GeneratorConfig.from_yaml(V18, repo_root=REPO).prompt_format == "sayso"
    set_prompt_format("sayso")


def test_generator_config_rejects_unknown_prompt_format(tmp_path):
    raw = yaml.safe_load(V18.read_text(encoding="utf-8"))
    raw["prompt_format"] = "bogus"
    recipe = tmp_path / "bogus.yaml"
    recipe.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="prompt_format"):
        GeneratorConfig.from_yaml(recipe, repo_root=REPO)
    set_prompt_format("sayso")


def test_generation_keeps_sayso_rendering_in_compact_format():
    set_prompt_format("sayso")
    sayso_prompt = system_prompt(FIXTURE_HOME, UTTERANCE)
    set_prompt_format("compact")
    assert system_prompt(FIXTURE_HOME, UTTERANCE) == sayso_prompt
    assert prompt_contract() == "production_v3"
    compact_prompt_text = compact_system_prompt(FIXTURE_HOME, UTTERANCE)
    assert compact_prompt_text != sayso_prompt
    assert "Static Context" not in compact_prompt_text


def test_sayso_format_row_bytes_unchanged_by_compact_path():
    set_prompt_format("sayso")
    spec = _named_spec("lights", "turn_on", "Turn on the {name}.")
    first = json.dumps(render_example(spec), ensure_ascii=False, sort_keys=True)
    second = json.dumps(render_example(spec), ensure_ascii=False, sort_keys=True)
    assert first == second
    row = json.loads(first)
    assert row["metadata"]["contract"] == "production_v3"
    assert "intent__" in first


def _preflight_rows(tmp_path: Path, rows: list[dict]):
    import sys

    sys.path.insert(0, str(REPO / "scripts"))
    from preflight import inspect_dataset

    dataset = tmp_path / "data.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    config = {
        "requirements": {
            "minimum_rows": 1,
            "minimum_positive_by_capability": {"media_players": 1},
            "minimum_positive_by_tool": {"media_player__HassMediaPause": 1},
            "minimum_family_examples": {},
            "required_positive_tools": ["media_player__HassMediaPause"],
        },
        "limits": {
            "max_negative_ratio_by_capability": {"media_players": 2.0},
            "max_duplicate_rate": 0.5,
            "max_conflict_rate": 0.5,
            "max_distribution_shift": 1.0,
        },
    }
    return inspect_dataset(dataset, config, {"dataset": {"family_shares": {"ordinary": 1.0}}})


def _namespaced_preflight_row() -> dict:
    from adapters.schema import v2_openai_tools

    schemas = {tool["function"]["name"]: tool for tool in v2_openai_tools()}
    namespaces = {"GetDateTime": "llm", "GetLiveContext": "homeassistant", "HassTurnOn": "intent", "HassTurnOff": "intent", "HassMediaPause": "media_player"}
    tools = []
    for name, namespace in namespaces.items():
        tool = json.loads(json.dumps(schemas[name]))
        tool["function"]["name"] = f"{namespace}__{name}"
        tools.append(tool)
    call = {"id": "call_1", "type": "function", "function": {"name": "media_player__HassMediaPause", "arguments": '{"name":"Living Room TV","domain":["media_player"]}'}}
    return {
        "messages": [
            {"role": "system", "content": "Devices:"},
            {"role": "user", "content": "Hold playback on the Living Room TV for now"},
            {"role": "assistant", "content": "", "train_on_turn": True, "tool_calls": [call]},
        ],
        "tools": tools,
        "metadata": {"family": "ordinary", "category": "ordinary", "capability": "media_players", "home_id": "fixture", "area_context": {}, "expected_target_names": ["Living Room TV"]},
    }


def test_preflight_counts_compact_rows_like_namespaced_rows(tmp_path):
    namespaced = _namespaced_preflight_row()
    compact = emit_compact_row(namespaced)
    assert compact["messages"][2]["tool_calls"][0]["function"]["name"] == "HassMediaPause"
    for row in (namespaced, compact):
        report, errors = _preflight_rows(tmp_path, [row])
        assert errors == []
        assert report["invalid_rows"] == 0
        assert report["positive_tools"]["media_player__HassMediaPause"] == 1


def test_preflight_still_rejects_compact_rows_missing_core_tools(tmp_path):
    compact = emit_compact_row(_namespaced_preflight_row())
    compact["tools"] = [tool for tool in compact["tools"] if tool["function"]["name"] != "HassTurnOff"]
    report, errors = _preflight_rows(tmp_path, [compact])
    assert report["invalid_rows"] == 1
    assert any("missing core tools ['intent__HassTurnOff']" in error for error in errors)


def test_same_seed_four_hundred_rows_match_homellm_conversion(tmp_path):
    def recipe(name: str) -> Path:
        text = (ROOT / "configs" / "generation" / f"{name}.yaml").read_text(encoding="utf-8")
        text = text.replace("count: 40000", "count: 400")
        text = text.replace("min_positive_per_operation: 40", "min_positive_per_operation: 0")
        text = text.replace("min_positive_per_tool: 100", "min_positive_per_tool: 0")
        text = text.replace("min_behavior_share: 0.003", "min_behavior_share: 0.0")
        text = text.replace("get_datetime_positive_min: 150", "get_datetime_positive_min: 1")
        path = tmp_path / f"{name}-400.yaml"
        path.write_text(text, encoding="utf-8")
        return path

    raw = {}
    for name in ("full_sft_v18", "full_sft_v18_compact"):
        config = GeneratorConfig.from_yaml(recipe(name), repo_root=REPO)
        raw[name] = run_generation(config)["rows"]
    assert len(raw["full_sft_v18"]) == 400
    assert raw["full_sft_v18"] == raw["full_sft_v18_compact"]

    config = GeneratorConfig.from_yaml(recipe("full_sft_v18_compact"), repo_root=REPO)
    output = tmp_path / "compact.jsonl"
    config.output_path = output
    config.manifest_path = tmp_path / "compact.manifest.json"
    run_build(config)
    written = [
        json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(written) == 400
    for sayso_row, compact_row in zip(raw["full_sft_v18"], written):
        expected = homellm_training_row(sayso_row)
        assert compact_row["messages"] == expected["messages"]
        assert compact_row["tools"] == expected["tools"]
        assert compact_row["metadata"]["contract"] == "compact_v2"
