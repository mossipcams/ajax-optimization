import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_wording_pile.py"
_spec = importlib.util.spec_from_file_location("build_wording_pile", SCRIPT)
bwp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bwp
_spec.loader.exec_module(bwp)

VALUE_KEYS = (
    "lights.set_brightness",
    "lights.set_color",
    "fans.set_speed",
    "climate.set_temperature",
    "media_players.volume_set",
    "covers.set_position",
)
EXPECTED_LIGHTS_TURN_ON_DIRECT = "Write 40 different things a person in a home might say to a voice assistant to make this happen (lights.turn_on; lights: turn on).\nStyle: a direct imperative command.\nEach phrasing must contain exactly one slot: {name} for the named device or {area} for the whole area. Do not use any other braces. Do not put a device noun such as light, fan or tv right after {name}. With {area}, also name the devices, for example 'turn on {area} lights'. Each phrasing must be 2 to 14 words. Vary wording and sentence shape.\nReply with only a JSON array of 40 strings, no commentary."


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(bwp.time, "sleep", lambda seconds: None)


def _item(key):
    return next(item for item in bwp.wording_operations() if item[0] == key)


def _record(monkeypatch, reply):
    prompts = []

    def fake_chat(endpoint, prompt, temperature, timeout=600):
        prompts.append(prompt)
        return reply(prompt) if callable(reply) else reply

    monkeypatch.setattr(bwp, "chat", fake_chat)
    return prompts


def _templates_from(prompt):
    return json.loads(prompt.split("Templates: ", 1)[1])


def _echo_op(op_key):
    return lambda prompt: json.dumps([op_key for _ in _templates_from(prompt)])


def test_every_value_op_is_trainable_and_its_writer_prompt_explains_the_value():
    assert {key for key, _, _ in bwp.value_operations()} == set(bwp.VALUE_OPS) == set(VALUE_KEYS)
    for key in VALUE_KEYS:
        _, cap, op = _item(key)
        prompt = bwp.write_prompt(key, cap, op, "direct", 3, values=True)
        assert "{value} exactly once" in prompt
        assert bwp.VALUE_OPS[key][0] in prompt


def test_value_template_with_name_or_area_is_accepted_for_every_value_op():
    for key in VALUE_KEYS:
        _, cap, op = _item(key)
        accepted = bwp.admit(
            ["set {name} to {value}"], op_key=key, cap=cap, op=op, style="direct",
            writer="w", seen=set(), banned=set(), counts=Counter(), values=True,
        )
        assert [entry["template"] for entry in accepted] == ["set {name} to {value}"]
        assert accepted[0]["slot"] == "name"
    _, cap, op = _item("lights.set_brightness")
    accepted = bwp.admit(
        ["set {area} lights to {value}"], op_key="lights.set_brightness", cap=cap, op=op, style="direct",
        writer="w", seen=set(), banned=set(), counts=Counter(), values=True,
    )
    assert accepted[0]["slot"] == "area"


def test_value_candidates_without_exactly_one_value_slot_are_discarded():
    _, cap, op = _item("lights.set_brightness")
    counts = Counter()
    accepted = bwp.admit(
        ["dim {name}", "set {name} to {value} {value}", "set {name} to {value} {name}", "set {name} to {value}"],
        op_key="lights.set_brightness", cap=cap, op=op, style="direct",
        writer="w", seen=set(), banned=set(), counts=counts, values=True,
    )
    assert [entry["template"] for entry in accepted] == ["set {name} to {value}"]
    assert counts["slot"] == 3
    assert counts["candidates"] == 4


def test_value_placeholder_is_rejected_when_value_mode_is_off():
    _, cap, op = _item("lights.set_brightness")
    counts = Counter()
    accepted = bwp.admit(
        ["set {name} to {value}"], op_key="lights.set_brightness", cap=cap, op=op, style="direct",
        writer="w", seen=set(), banned=set(), counts=counts,
    )
    assert accepted == []
    assert counts["slot"] == 1


def test_value_write_keeps_only_templates_with_one_value_slot(monkeypatch, tmp_path):
    monkeypatch.setattr(bwp, "eval_keys", lambda: set())
    prompts = _record(monkeypatch, json.dumps([
        "set {name} to {value}", "dim {name}", "set {area} lights to {value}", "set {name} to {value} {value}",
    ]))
    out = tmp_path / "values.jsonl"
    assert bwp.main(["write", "--url", "u", "--model", "writer", "--values", "--ops", "lights.set_brightness",
                     "--n", "4", "--out", str(out)]) == 0
    assert len(prompts) == len(bwp.STYLES)
    assert all("{value} exactly once" in prompt for prompt in prompts)
    entries = bwp.read_pile(out)
    assert {entry["template"] for entry in entries} == {"set {name} to {value}", "set {area} lights to {value}"}
    assert {entry["op"] for entry in entries} == {"lights.set_brightness"}
    assert {entry["slot"] for entry in entries} == {"name", "area"}


def test_values_flag_defaults_to_all_value_ops_and_refuses_other_ops(monkeypatch, tmp_path):
    monkeypatch.setattr(bwp, "eval_keys", lambda: set())
    prompts = _record(monkeypatch, "[\"set {name} to {value}\"]")
    assert bwp.main(["write", "--url", "u", "--model", "m", "--values", "--n", "2", "--out", str(tmp_path / "v")]) == 0
    assert len(prompts) == len(VALUE_KEYS) * len(bwp.STYLES)
    with pytest.raises(SystemExit, match="unknown operations"):
        bwp.main(["write", "--url", "u", "--model", "m", "--values", "--ops", "lights.turn_on", "--out", str(tmp_path / "x")])


def test_verifier_is_shown_value_template_with_sample_text_filled_in(monkeypatch, tmp_path):
    pile = tmp_path / "pile.jsonl"
    template = "set {name} to {value}"
    pile.write_bytes(bwp.pile_bytes([{
        "id": bwp.template_id(template), "op": "lights.set_brightness", "style": "direct",
        "template": template, "slot": "name", "writer": "w",
    }]))
    prompts = _record(monkeypatch, _echo_op("lights.set_brightness"))
    assert bwp.main(["verify", "--url", "u", "--model", "verifier", "--pile", str(pile)]) == 0
    assert len(prompts) == 1
    assert _templates_from(prompts[0]) == ["set desk lamp to 40 percent"]
    assert "sample text filled" in prompts[0]
    entry = bwp.read_pile(pile)[0]
    assert entry["template"] == template
    assert entry["verify"] == {"model": "verifier", "op": "lights.set_brightness", "agree": True}


def test_verifier_sample_for_area_templates_uses_the_area_sample(monkeypatch, tmp_path):
    pile = tmp_path / "pile.jsonl"
    template = "set {area} lights to {value}"
    pile.write_bytes(bwp.pile_bytes([{
        "id": bwp.template_id(template), "op": "lights.set_brightness", "style": "direct",
        "template": template, "slot": "area", "writer": "w",
    }]))
    prompts = _record(monkeypatch, _echo_op("lights.set_brightness"))
    assert bwp.main(["verify", "--url", "u", "--model", "verifier", "--pile", str(pile)]) == 0
    assert _templates_from(prompts[0]) == ["set kitchen lights to 40 percent"]


def test_plain_templates_are_verified_unfilled_and_apart_from_value_templates(monkeypatch, tmp_path):
    pile = tmp_path / "pile.jsonl"
    rows = [
        {"id": bwp.template_id(t), "op": "lights.set_brightness", "style": "direct",
         "template": t, "slot": "name", "writer": "w"}
        for t in ("dim {name}", "set {name} to {value}")
    ]
    pile.write_bytes(bwp.pile_bytes(rows))
    prompts = _record(monkeypatch, _echo_op("lights.set_brightness"))
    assert bwp.main(["verify", "--url", "u", "--model", "verifier", "--pile", str(pile)]) == 0
    assert len(prompts) == 2
    assert sorted(_templates_from(prompt)[0] for prompt in prompts) == ["dim {name}", "set desk lamp to 40 percent"]


def test_default_writer_prompt_matches_the_pre_change_output(monkeypatch, tmp_path):
    _, cap, op = _item("lights.turn_on")
    assert bwp.write_prompt("lights.turn_on", cap, op, "direct", 40) == EXPECTED_LIGHTS_TURN_ON_DIRECT
    monkeypatch.setattr(bwp, "eval_keys", lambda: set())
    prompts = _record(monkeypatch, "[\"turn on {name}\"]")
    assert bwp.main(["write", "--url", "u", "--model", "m", "--ops", "lights.turn_on,lights.set_brightness",
                     "--n", "40", "--out", str(tmp_path / "p")]) == 0
    assert len(prompts) == 2 * len(bwp.STYLES)
    assert prompts[0] == EXPECTED_LIGHTS_TURN_ON_DIRECT
    assert not any("{value}" in prompt for prompt in prompts)


def test_finalize_accepts_value_entries_without_schema_change(tmp_path):
    rows = [
        {"id": bwp.template_id(t), "op": "covers.set_position", "style": "polite", "template": t, "slot": "name",
         "writer": "writer-model", "verify": {"model": "verifier", "op": "covers.set_position", "agree": True}}
        for t in ("set {name} to {value}", "move {name} to {value}")
    ]
    pile = tmp_path / "in.jsonl"
    pile.write_bytes(bwp.pile_bytes(rows))
    out = tmp_path / "out.jsonl"
    manifest = tmp_path / "manifest.json"
    assert bwp.main(["finalize", "--pile", str(pile), "--out", str(out), "--manifest", str(manifest)]) == 0
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["per_op"] == {"covers.set_position": 2}
    assert set(bwp.read_pile(out)[0]) == {"id", "op", "style", "template", "slot", "writer", "verify"}
