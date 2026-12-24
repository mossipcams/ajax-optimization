from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMPACT_CONFIG = "training/configs/generation/full_sft_v18_compact.yaml"


@pytest.fixture()
def sayso(tmp_path, monkeypatch):
    loader = importlib.machinery.SourceFileLoader("sayso_compact_evals", str(ROOT / "sayso"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    monkeypatch.setattr(module, "STATE", tmp_path / "state")
    monkeypatch.setattr(module, "TRAINS", tmp_path / "state" / "train")
    monkeypatch.setattr(module, "EVAL_RESULTS", tmp_path / "runs")
    return module


def test_clean_interpreter_imports_eval_runner():
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-c", "import training_paths; training_paths.configure(); import evals.runner"],
        cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("config,expected", [
    (COMPACT_CONFIG, "compact"),
    ("training/configs/generation/full_sft_v18.yaml", "sayso"),
])
@pytest.mark.parametrize("checkpoint", ["/checkpoint/final", "/model.gguf"])
def test_eval_checkpoint_passes_config_prompt_format(sayso, monkeypatch, config, expected, checkpoint):
    assert (ROOT / config).is_file()
    commands = []
    monkeypatch.setattr(sayso.subprocess, "run",
                        lambda command, **kwargs: commands.append(command) or subprocess.CompletedProcess(command, 0))
    sayso.eval_checkpoint(checkpoint, "out", "smoke", prompt_format=sayso.config_prompt_format(config))
    assert commands[0][commands[0].index("--prompt-format") + 1] == expected


def test_canary_and_selection_use_the_run_format(sayso, tmp_path, monkeypatch):
    formats = []

    def fake_eval(checkpoint, out_name, suite, profile=None, prompt_format="sayso"):
        formats.append(prompt_format)
        return True, {"promotion": {"summary": {"flags": {}, "overall_pass_rate": 1.0, "passed": 1, "total": 1},
                                    "result_dir": "x"}}

    record = {"run_id": "r1", "validated": True, "validated_sha256": "abc", "config": COMPACT_CONFIG,
              "dataset_path": str(tmp_path / "d.jsonl"), "rendered_path": str(tmp_path / "r.jsonl")}
    for name in ("ensure_vm", "check_trainer_python", "settle_gpu"):
        monkeypatch.setattr(sayso, name, lambda: None)
    monkeypatch.setattr(sayso, "current", lambda: record)
    monkeypatch.setattr(sayso, "write_current", lambda rec: None)
    monkeypatch.setattr(sayso, "digest", lambda path: "abc")
    monkeypatch.setattr(sayso, "render_and_stage", lambda rec: "/staged.jsonl")
    monkeypatch.setattr(sayso, "run", lambda command, **kwargs: None)
    monkeypatch.setattr(sayso, "eval_checkpoint", fake_eval)
    monkeypatch.setattr(sayso, "eval_heldout",
                        lambda *args: {"pass_rate": 1.0, "total": 1, "result_dir": "y"})
    sayso.cmd_canary(argparse.Namespace(reuse_checkpoint=False, model="350m"))
    sayso.score_checkpoint({"train_id": "T", "output": "/out", "config": COMPACT_CONFIG}, "final", set())
    assert formats == ["compact", "compact"]


def test_release_eval_scores_champion_and_candidate_with_their_own_formats(sayso, tmp_path, monkeypatch):
    champion = tmp_path / "champion.gguf"
    champion.write_text("champion")
    baseline = tmp_path / "baseline.json"
    sayso.save(baseline, {"eval": {"champion": {"name": "c", "gguf": str(champion),
                                                "gguf_sha256": sayso.digest(champion)}}})
    calls = []

    def fake_eval(checkpoint, out_name, suite, profile=None, prompt_format="sayso"):
        calls.append((Path(checkpoint).name, prompt_format))
        return True, {suite: {"result_dir": "x"}}

    monkeypatch.setattr(sayso, "BASELINE", baseline)
    monkeypatch.setattr(sayso, "ensure_vm", lambda: None)
    monkeypatch.setattr(sayso, "export_release", lambda *args: (tmp_path / "candidate.gguf", "sha"))
    monkeypatch.setattr(sayso, "eval_checkpoint", fake_eval)
    monkeypatch.setattr(sayso, "outcomes", lambda summary: [])
    monkeypatch.setattr(sayso, "safety_flags", set)
    monkeypatch.setattr(sayso, "sensitive_names_by_case", dict)
    monkeypatch.setattr(sayso, "compare_release",
                        lambda *args, **kwargs: {"passed": True, "failures": [], "suites": {}})
    monkeypatch.setattr(sayso, "digest", lambda path: sayso.load(baseline)["eval"]["champion"]["gguf_sha256"])
    monkeypatch.setattr(sayso, "host_path", lambda path: champion)
    sayso.save_training({"train_id": "T", "trained": True, "selected_checkpoint": "/out/final",
                         "config": COMPACT_CONFIG})
    sayso.cmd_eval(argparse.Namespace(train_id="T"))
    assert set(calls) == {("candidate.gguf", "compact"), ("champion.gguf", "sayso")}
    assert len(calls) == 2 * len(sayso.RELEASE_SUITES)


@pytest.mark.parametrize("extra,expected", [([], "sayso"), (["--prompt-format", "compact"], "compact")])
def test_checkpoint_eval_forwards_prompt_format(tmp_path, monkeypatch, extra, expected):
    monkeypatch.syspath_prepend(str(ROOT / "training/scripts"))
    from scripts import eval_checkpoint_cpu as script

    seen = {}
    monkeypatch.setattr(script, "checkpoint_predictor", lambda path, threads: (None, {}))
    monkeypatch.setattr(script.runner, "RESULTS_DIR", script.runner.RESULTS_DIR)
    monkeypatch.setattr(script.runner, "evaluate",
                        lambda cases, adapter, prompt_format: seen.update(evaluated=prompt_format) or [])
    monkeypatch.setattr(script.runner, "write_run",
                        lambda **kwargs: seen.update(metadata=kwargs["extra_metadata"]) or tmp_path)
    monkeypatch.setattr(script, "summarize", lambda results: {"passed": 0, "total": 0})
    monkeypatch.setattr(sys, "argv", ["eval", "ckpt", "--suite", "regression", "--out", str(tmp_path), *extra])
    assert script.main() == 0
    assert seen["evaluated"] == expected
    assert seen["metadata"]["prompt_format"] == expected
