from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from generators.piles import load_pile

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_wording_pile.py"
_spec = importlib.util.spec_from_file_location("build_wording_pile", SCRIPT)
bwp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bwp
_spec.loader.exec_module(bwp)


def _entry(template: str, op: str = "lights.turn_on", writer: str = "w", model: str = "v", agree: bool | None = True):
    entry = {
        "id": bwp.template_id(template),
        "op": op,
        "style": "direct",
        "template": template,
        "slot": "area" if "{area}" in template else "name",
        "writer": writer,
    }
    if agree is not None:
        entry["verify"] = {"model": model, "op": op, "agree": agree}
    return entry


def _write_pile(path: Path, entries: list[dict], key_orders: list[list[str]] | None = None) -> bytes:
    lines = []
    for index, entry in enumerate(entries):
        order = (key_orders[index] if key_orders else None) or sorted(entry)
        lines.append(json.dumps({key: entry[key] for key in order}) + "\n")
    raw = "".join(lines).encode("utf-8")
    path.write_bytes(raw)
    return raw


def _merge(piles: list[Path], out: Path, manifest: Path) -> int:
    return bwp.main([
        "merge",
        "--piles", *[str(path) for path in piles],
        "--out", str(out),
        "--manifest", str(manifest),
    ])


def test_merge_keeps_input_order_and_bytes(tmp_path):
    a_entries = [_entry("turn on {name}"), _entry("dim {name}")]
    b_entries = [_entry("kill {name}"), _entry("raise the {area} lights", op="lights.turn_on")]
    a = _write_pile(tmp_path / "a.jsonl", a_entries)
    b = _write_pile(tmp_path / "b.jsonl", b_entries, key_orders=[
        ["writer", "template", "op", "style", "id", "slot", "verify"],
        ["template", "writer", "verify", "op", "style", "slot", "id"],
    ])
    out = tmp_path / "merged.jsonl"
    manifest = tmp_path / "merged.manifest.json"
    assert _merge([tmp_path / "a.jsonl", tmp_path / "b.jsonl"], out, manifest) == 0
    assert out.read_bytes() == a + b


def test_merge_rejects_duplicate_ids(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    _write_pile(a, [_entry("turn on {name}")])
    _write_pile(b, [_entry("turn on {name}")])
    with pytest.raises(SystemExit, match="duplicate id"):
        _merge([a, b], tmp_path / "out.jsonl", tmp_path / "out.manifest.json")


def test_merge_rejects_unverified_entries(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    _write_pile(a, [_entry("turn on {name}", agree=False)])
    _write_pile(b, [_entry("dim {name}", agree=None)])
    with pytest.raises(SystemExit, match="verify.agree"):
        _merge([a, b], tmp_path / "out.jsonl", tmp_path / "out.manifest.json")


def test_merge_manifest_lists_each_source(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    _write_pile(a, [_entry("turn on {name}", writer="w1", model="v1")])
    _write_pile(b, [_entry("dim {name}", writer="w2", model="v2"), _entry("off {name}", writer="w2", model="v2")])
    out = tmp_path / "merged.jsonl"
    manifest_path = tmp_path / "merged.manifest.json"
    assert _merge([a, b], out, manifest_path) == 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest) == {"sha256", "count", "per_op", "sources", "created"}
    assert manifest["count"] == 3
    assert manifest["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert manifest["per_op"] == {"lights.turn_on": 3}
    assert manifest["sources"] == [
        {
            "file": "a.jsonl",
            "sha256": hashlib.sha256(a.read_bytes()).hexdigest(),
            "count": 1,
            "writers": ["w1"],
            "verifiers": ["v1"],
        },
        {
            "file": "b.jsonl",
            "sha256": hashlib.sha256(b.read_bytes()).hexdigest(),
            "count": 2,
            "writers": ["w2"],
            "verifiers": ["v2"],
        },
    ]


def test_merged_pile_loads_and_first_input_keeps_cell_order(tmp_path):
    a_entries = [
        _entry("set {name} brightness to {value}", op="lights.set_brightness"),
        _entry("turn on {name}"),
        _entry("turn {name} brightness up to {value}", op="lights.set_brightness"),
        _entry("dim {name}"),
    ]
    b_entries = [_entry("kill {name}"), _entry("set {name} to {value}", op="lights.set_brightness")]
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    _write_pile(a, a_entries)
    _write_pile(b, b_entries)
    out = tmp_path / "merged.jsonl"
    manifest_path = tmp_path / "merged.manifest.json"
    assert _merge([a, b], out, manifest_path) == 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pile = load_pile(out, manifest["sha256"])
    plain = [entry["template"] for entry in pile.entries if "{value}" not in entry["template"]]
    assert plain == ["turn on {name}", "dim {name}", "kill {name}"]
    cell = [entry["template"] for entry in pile._by_cell[("lights.turn_on", "name")]]
    assert cell == ["turn on {name}", "dim {name}", "kill {name}"]