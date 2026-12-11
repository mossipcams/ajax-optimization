#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_reference_balance.py"


def make_row(user_text, calls, capability="lights", metadata=None, assistant_text=None):
    system = (
        "You are 'Al', a helpful AI Assistant.\n"
        "Devices:\n"
        "## Area: Pantry\n"
        "light.pantry_light 'Pantry Light' = off;\n"
        "light.pantry_light 'Pantry Glow' = off;\n"
        "fan.pantry_fan 'Pantry Fan' = off;\n"
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_text},
    ]
    if calls:
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": f"call_{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(calls)
            ],
        })
    elif assistant_text is not None:
        messages.append({"role": "assistant", "content": assistant_text})
    meta = {"family": "ordinary", "capability": capability, "operation": "turn_on"}
    meta.update(metadata or {})
    return {"messages": messages, "tools": [], "metadata": meta}


def run_script(tmp_path, rows, *extra_args):
    if isinstance(rows, dict):
        rows = [rows]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), str(corpus), *extra_args],
        capture_output=True, text=True,
    )
    return result


def test_verbatim_name(tmp_path):
    row = make_row("turn on the pantry light", [("HassTurnOn", {"name": "Pantry Light"})])
    result = run_script(tmp_path, row)
    assert result.returncode == 0
    assert "verbatim_name" in result.stdout


def test_listed_alias(tmp_path):
    row = make_row("turn on the pantry glow", [("HassTurnOn", {"name": "Pantry Light"})])
    result = run_script(tmp_path, row)
    assert result.returncode == 0
    assert "listed_alias" in result.stdout


def test_generic(tmp_path):
    row = make_row("turn on the light by the door", [("HassTurnOn", {"name": "Pantry Light"})])
    result = run_script(tmp_path, row)
    assert result.returncode == 0
    assert "generic" in result.stdout


def test_area_only_and_unnamed(tmp_path):
    row = make_row("what is in the pantry", [("GetLiveContext", {"area": "Pantry"}), ("GetDateTime", {})])
    result = run_script(tmp_path, row)
    assert result.returncode == 0
    assert "area_only" in result.stdout
    assert "unnamed" in result.stdout


def test_none_and_labels(tmp_path):
    rows = [
        make_row("blah blah gibberish", [], capability="lights",
                 metadata={"no_action_reason": "not_understood"}, assistant_text="Sorry?"),
        make_row("which pantry light?", [], capability="fans",
                 metadata={"no_action_reason": "clarify"}, assistant_text="Which one?"),
        make_row("the basement has nothing", [], capability="covers",
                 metadata={"no_action_reason": "area_unavailable"}, assistant_text="No covers there."),
    ]
    result = run_script(tmp_path, rows)
    assert result.returncode == 0
    assert "none" in result.stdout


def test_derived_from_expected_target_names(tmp_path):
    rows = [
        make_row("switch off the pantry glow please", [], capability="lights",
                 metadata={"expected_target_names": ["Pantry Light"], "no_action_reason": "clarify"},
                 assistant_text="Which pantry light?"),
    ]
    result = run_script(tmp_path, rows)
    assert result.returncode == 0
    assert "listed_alias" in result.stdout


def test_derived_from_spoken_targets(tmp_path):
    rows = [
        make_row("turn on the pantry light", [], capability="lights",
                 metadata={"spoken_targets": {"Pantry Light": "pantry light"}},
                 assistant_text="That device is not supported."),
    ]
    result = run_script(tmp_path, rows)
    assert result.returncode == 0
    assert "verbatim_name" in result.stdout


def test_json_output(tmp_path):
    row = make_row("turn on the pantry light", [("HassTurnOn", {"name": "Pantry Light"})])
    out = tmp_path / "table.json"
    result = run_script(tmp_path, row, "--json", str(out))
    assert result.returncode == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["named_act_calls"]["total"] == 1
    assert data["shares"]["verbatim_name"] == 1.0
    assert any(cell["form"] == "verbatim_name" and cell["act"] == 1 for cell in data["cells"])


def test_min_nonverbatim_share_pass_and_fail(tmp_path):
    verbatim = make_row("turn on the pantry light", [("HassTurnOn", {"name": "Pantry Light"})])
    generic = make_row("turn on the light by the door", [("HassTurnOn", {"name": "Pantry Light"})])
    assert run_script(tmp_path, [verbatim], "--min-nonverbatim-share", "0.0").returncode == 0
    result = run_script(tmp_path, [verbatim], "--min-nonverbatim-share", "0.5")
    assert result.returncode == 1
    assert "GATE FAIL" in result.stderr


def test_min_act_share_gate(tmp_path):
    clarify_row = make_row("which pantry light?", [], capability="lights",
                           metadata={"no_action_reason": "clarify", "expected_target_names": ["Pantry Light"]},
                           assistant_text="Which one?")
    act_row = make_row("turn on the pantry light", [("HassTurnOn", {"name": "Pantry Light"})])
    result = run_script(tmp_path, [act_row, clarify_row], "--min-act-share", "0.9", "--min-cell-rows", "1")
    assert result.returncode == 1
    assert "lights/verbatim_name" in result.stderr
    result = run_script(tmp_path, [act_row, clarify_row], "--min-act-share", "0.9", "--min-cell-rows", "5")
    assert result.returncode == 0
    result = run_script(tmp_path, [act_row], "--min-act-share", "0.9", "--min-cell-rows", "1")
    assert result.returncode == 0


def test_no_thresholds_exits_zero(tmp_path):
    row = make_row("turn on the pantry light", [("HassTurnOn", {"name": "Pantry Light"})])
    result = run_script(tmp_path, [row])
    assert result.returncode == 0
    assert "named act calls: 1" in result.stdout


def test_clarify_derived_verbatim_name(tmp_path):
    row = make_row("what is the pantry light doing", [], capability="lights",
                   metadata={"no_action_reason": "clarify"}, assistant_text="It is off.")
    result = run_script(tmp_path, row)
    assert result.returncode == 0
    lights_line = next(line for line in result.stdout.splitlines() if line.startswith("lights"))
    assert lights_line.split() == ["lights", "verbatim_name", "0", "1", "0"]


def test_clarify_derived_listed_alias(tmp_path):
    row = make_row("what is the pantry glow doing", [], capability="lights",
                   metadata={"no_action_reason": "clarify"}, assistant_text="It is off.")
    result = run_script(tmp_path, row)
    assert result.returncode == 0
    lights_line = next(line for line in result.stdout.splitlines() if line.startswith("lights"))
    assert lights_line.split() == ["lights", "listed_alias", "0", "1", "0"]


def test_clarify_derived_generic(tmp_path):
    row = make_row("is the light on", [], capability="lights",
                   metadata={"no_action_reason": "clarify"}, assistant_text="Which light?")
    result = run_script(tmp_path, row)
    assert result.returncode == 0
    lights_line = next(line for line in result.stdout.splitlines() if line.startswith("lights"))
    assert lights_line.split() == ["lights", "generic", "0", "1", "0"]


def test_generic_cell_act_share_gate(tmp_path):
    act_row = make_row("turn on the light by the door", [("HassTurnOn", {"name": "Pantry Light"})])
    clarify_row = make_row("which light?", [], capability="lights",
                           metadata={"no_action_reason": "clarify"}, assistant_text="Which one?")
    result = run_script(tmp_path, [act_row, clarify_row], "--min-act-share", "0.9", "--min-cell-rows", "1")
    assert result.returncode == 1
    assert "lights/generic" in result.stderr
    result = run_script(tmp_path, [act_row, clarify_row], "--min-act-share", "0.4", "--min-cell-rows", "1")
    assert result.returncode == 0


def test_by_tool_keying(tmp_path):
    rows = [
        make_row("turn on the pantry light", [("home__HassTurnOn", {"name": "Pantry Light"})]),
        make_row("is the light on", [], capability="lights",
                 metadata={"no_action_reason": "clarify"}, assistant_text="Which light?"),
    ]
    result = run_script(tmp_path, rows, "--by", "tool")
    assert result.returncode == 0
    turn_on_line = next(line for line in result.stdout.splitlines() if line.startswith("HassTurnOn"))
    assert turn_on_line.split() == ["HassTurnOn", "verbatim_name", "1", "0", "0"]
    lights_line = next(line for line in result.stdout.splitlines() if line.startswith("lights"))
    assert lights_line.split() == ["lights", "generic", "0", "1", "0"]


def test_min_key_nonverbatim_share_gate(tmp_path):
    verbatim = make_row("turn on the pantry light", [("home__HassTurnOn", {"name": "Pantry Light"})])
    generic = make_row("turn on the light by the door", [("home__HassLightSet", {"name": "Pantry Light"})])
    rows = [verbatim, verbatim, verbatim, verbatim, generic]
    result = run_script(tmp_path, rows, "--by", "tool", "--min-key-nonverbatim-share", "0.5", "--min-cell-rows", "1")
    assert result.returncode == 1
    assert "HassTurnOn" in result.stderr
    result = run_script(tmp_path, rows, "--by", "tool", "--min-key-nonverbatim-share", "0.0", "--min-cell-rows", "1")
    assert result.returncode == 0
    result = run_script(tmp_path, rows, "--by", "tool", "--min-key-nonverbatim-share", "0.5", "--min-cell-rows", "10")
    assert result.returncode == 0