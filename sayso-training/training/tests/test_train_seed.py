from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "training" / "scripts"


def load_train_common():
    spec = importlib.util.spec_from_file_location("train_common_seed_test", SCRIPTS / "train_common.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_sayso():
    loader = importlib.machinery.SourceFileLoader("sayso_cli_seed_test", str(ROOT / "sayso"))
    spec = importlib.util.spec_from_loader("sayso_cli_seed_test", loader)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parser_seed_defaults_to_20260922():
    common = load_train_common()
    args = common.build_parser().parse_args([])
    assert args.seed == 20260922
    assert common.SEED == 20260922


def test_parser_seed_accepts_7():
    common = load_train_common()
    args = common.build_parser().parse_args(["--seed", "7"])
    assert args.seed == 7


def test_recipe_uses_the_parsed_seed():
    common = load_train_common()
    args = common.build_parser().parse_args(["--seed", "7"])
    assert common.recipe(args, evaluating=False)["seed"] == 7
    default_args = common.build_parser().parse_args([])
    assert common.recipe(default_args, evaluating=False)["seed"] == common.SEED


def test_manifest_records_the_seed(tmp_path):
    common = load_train_common()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    args = common.build_parser().parse_args(["--seed", "7", "--out", "/tmp/x", "--canary",
                                             "--data", "/data.jsonl"])
    args.model = str(model)
    manifest = common.build_manifest(args, {"seed": 7}, "data-sha", backend="hf", trainer_sha256="t")
    assert manifest["seed"] == 7
    legacy = SimpleNamespace(canary=True, stop_at_step=250, model=str(model), data="/data.jsonl",
                             eval_data=None)
    legacy_manifest = common.build_manifest(legacy, {"seed": 1}, "data-sha", backend="hf", trainer_sha256="t")
    assert legacy_manifest["seed"] == common.SEED


def test_train_seed_args_only_when_a_seed_is_set():
    sayso = load_sayso()
    assert sayso.train_seed_args(None) == []
    assert sayso.train_seed_args(7) == ["--seed", "7"]


def test_new_run_records_the_train_seed_or_none(tmp_path, monkeypatch):
    sayso = load_sayso()
    monkeypatch.setattr(sayso, "STATE", tmp_path / "state")
    monkeypatch.setattr(sayso, "new_id", lambda: "R1")
    state = sayso.new_run(SimpleNamespace(model="350m", hypothesis="h", config="c", accept_drift=None,
                                          train_seed=7))
    assert state["train_seed"] == 7
    monkeypatch.setattr(sayso, "STATE", tmp_path / "state2")
    legacy_state = sayso.new_run(SimpleNamespace(model="350m", hypothesis="h", config="c", accept_drift=None))
    assert legacy_state["train_seed"] is None


def test_run_parser_accepts_train_seed(monkeypatch):
    sayso = load_sayso()
    captured = {}
    monkeypatch.setattr(sayso, "cmd_run", lambda args: captured.update(args=args))
    monkeypatch.setattr(sys, "argv", ["sayso", "run", "--model", "350m", "--hypothesis", "h",
                                      "--train-seed", "7"])
    sayso.main()
    assert captured["args"].train_seed == 7
