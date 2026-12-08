from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def sayso(tmp_path, monkeypatch):
    loader = importlib.machinery.SourceFileLoader("sayso_lifecycle", str(ROOT / "sayso"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    monkeypatch.setattr(module, "STATE", tmp_path / "state")
    monkeypatch.setattr(module, "TRAINS", tmp_path / "state" / "train")
    monkeypatch.setattr(module, "EVAL_RESULTS", tmp_path / "runs")
    for name in ("ensure_vm", "gpu", "settle_gpu", "check_trainer_python"):
        monkeypatch.setattr(module, name, lambda *args: None)
    monkeypatch.setattr(module, "ensure_pinned", lambda: {"git_commit": "c0de", "sayso_commit": "5a75"})
    monkeypatch.setattr(module, "render_and_stage", lambda record: "/staged.jsonl")
    monkeypatch.setattr(module, "run", lambda command, **kwargs: None)
    return module


def args(**values):
    return argparse.Namespace(**{"train_id": None, "manual_override": False, "reason": None, **values})


def promote_dataset(sayso, tmp_path, run_id):
    dataset = tmp_path / f"{run_id}.jsonl"
    dataset.write_text(run_id)
    record = {"run_id": run_id, "dataset_path": str(dataset), "dataset_sha256": sayso.digest(dataset),
              "rendered_path": str(dataset), "git_commit": "gen", "config": "cfg.yaml"}
    sayso.write_current(record)
    sayso.save(sayso.STATE / "promoted_dataset.json",
               {"promoted": True, "validation_passed": True, "canary_passed": True, "run_id": run_id,
                "dataset_sha256": record["dataset_sha256"], "rendered_sha256": record["dataset_sha256"]})
    return record


def test_training_leaves_the_newer_candidate_current(sayso, tmp_path, monkeypatch):
    monkeypatch.setattr(sayso, "check_trainable", lambda *args: None)
    promote_dataset(sayso, tmp_path, "A")
    newer = {"run_id": "B", "dataset_path": str(tmp_path / "A.jsonl")}
    sayso.write_current(newer)
    sayso.cmd_train(args())
    assert sayso.load(sayso.STATE / "current.json") == {"run_id": "B"}
    training = sayso.training_run(args())
    assert training["dataset_run_id"] == "A"
    assert training["trained"] is True
    assert training["git_commit"] == "c0de" and training["sayso_commit"] == "5a75"
    assert sayso.load(sayso.STATE / "A.json")["trained"] is True


def test_eval_targets_the_trained_run_not_a_candidate_generated_afterwards(sayso, tmp_path, monkeypatch):
    monkeypatch.setattr(sayso, "check_trainable", lambda *args: None)
    promote_dataset(sayso, tmp_path, "A")
    sayso.cmd_train(args())
    sayso.write_current({"run_id": "B", "dataset_path": str(tmp_path / "A.jsonl")})
    with pytest.raises(SystemExit, match="selected checkpoint"):
        sayso.cmd_eval(args())
    assert sayso.training_run(args())["dataset_run_id"] == "A"


def test_retraining_cannot_be_promoted_with_the_previous_runs_eval(sayso, tmp_path, monkeypatch):
    monkeypatch.setattr(sayso, "check_trainable", lambda *args: None)
    promote_dataset(sayso, tmp_path, "A")
    sayso.cmd_train(args())
    first = sayso.training_run(args())
    gguf = tmp_path / "first.gguf"
    gguf.write_bytes(b"GGUF")
    first.update(release={"checkpoint": "x", "gguf": str(gguf), "gguf_sha256": sayso.digest(gguf)},
                 final_metrics={"promotion": {}}, final_eval_passed=False)
    sayso.save_training(first)
    sayso.cmd_train(args())
    assert sayso.training_run(args())["train_id"] != first["train_id"]
    with pytest.raises(SystemExit, match="completed release evaluation"):
        sayso.cmd_promote_model(args(manual_override=True, reason="ship it"))


def test_promotion_refuses_a_gguf_that_changed_after_eval(sayso, tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    training = {"train_id": "T", "trained": True, "final_metrics": {"promotion": {}}, "final_eval_passed": True,
                "release": {"checkpoint": "x", "gguf": str(gguf), "gguf_sha256": sayso.digest(gguf)}}
    sayso.save_training(training)
    gguf.write_bytes(b"GGUF changed")
    with pytest.raises(SystemExit, match="changed after it was evaluated"):
        sayso.cmd_promote_model(args())


def test_select_prefers_fewer_safety_flags_then_pass_rate_then_earlier_step(sayso):
    table = {"checkpoint-200": {"pass_rate": 0.9, "safety_flags": 1},
             "checkpoint-400": {"pass_rate": 0.7, "safety_flags": 0},
             "checkpoint-600": {"pass_rate": 0.7, "safety_flags": 0},
             "final": {"pass_rate": 0.6, "safety_flags": 0}}
    assert sayso.select_checkpoint(table) == "checkpoint-400"


def rows(passed, category="c", flags=None, calls=None):
    return [{"case_id": f"case-{i}", "category": category, "passed": value, "outcome": "x",
             "flags": (flags or {}).get(i, []),
             "expected": {"response_type": "action", "calls": list((calls or {}).get(i, []))}}
            for i, value in enumerate(passed)]


def compare(sayso, candidate, champion, names=None):
    return sayso.compare_release(candidate, champion, safety={"unsafe", "wrong_domain"}, sensitive_names=names)


LIGHT = {"name": "intent__HassTurnOn", "arguments": {"name": "Kitchen Light", "domain": ["light"]}}
CLIMATE = {"name": "climate__HassClimateSetTemperature", "arguments": {"name": "Hallway Thermostat", "temperature": 70}}
LOCK = {"name": "intent__HassTurnOff", "arguments": {"name": "Front Door", "domain": ["lock"]}}
GARAGE = {"name": "intent__HassTurnOff", "arguments": {"name": "Kitchen Door", "device_class": ["garage"]}}


def test_release_needs_more_wins_than_losses_on_promotion(sayso):
    champion = {"promotion": rows([True, False, False, True])}
    better = compare(sayso, {"promotion": rows([True, True, False, True])}, champion)
    assert better["passed"] and better["suites"]["promotion"]["wins"] == ["case-1"]
    tie = compare(sayso, {"promotion": rows([False, True, False, True])}, champion)
    assert not tie["passed"] and "needs more wins than losses" in tie["failures"][0]


def test_release_rejects_new_non_sensitive_flag_total_even_when_better(sayso):
    champion = {"promotion": rows([False, False, True])}
    candidate = {"promotion": rows([True, True, True], flags={2: ["unsafe", "harmless"]})}
    report = compare(sayso, candidate, champion)
    assert report["suites"]["promotion"]["new_safety_flags"] == []
    assert report["suites"]["promotion"]["flag_totals"]["unsafe"] == {"candidate": 1, "champion": 0}
    assert not report["passed"]
    assert any("unsafe on non-sensitive cases 1 vs champion 0" in failure for failure in report["failures"])


def test_fewer_non_sensitive_flag_totals_pass_even_on_different_cases(sayso):
    champion = {"promotion": rows([False, False, False, True], flags={0: ["wrong_domain"], 1: ["wrong_domain"]})}
    candidate = {"promotion": rows([True, True, True, True], flags={2: ["wrong_domain"]})}
    report = compare(sayso, candidate, champion)
    assert report["passed"], report["failures"]
    assert report["suites"]["promotion"]["flag_totals"]["wrong_domain"] == {"candidate": 1, "champion": 2}


def test_one_more_non_sensitive_flag_than_champion_fails(sayso):
    champion = {"promotion": rows([False, True, True, True], flags={0: ["wrong_domain"]})}
    candidate = {"promotion": rows([True, True, True, True], flags={1: ["wrong_domain"], 2: ["wrong_domain"]})}
    report = compare(sayso, candidate, champion)
    assert not report["passed"]
    assert report["suites"]["promotion"]["flag_totals"]["wrong_domain"] == {"candidate": 2, "champion": 1}
    assert any("wrong_domain on non-sensitive cases 2 vs champion 1" in failure for failure in report["failures"])


def test_new_flag_on_sensitive_case_fails_even_when_totals_drop(sayso):
    champion = {"promotion": rows([True, False, False], flags={1: ["wrong_domain"], 2: ["wrong_domain"]},
                                  calls={0: [CLIMATE]})}
    candidate = {"promotion": rows([True, True, True], flags={0: ["wrong_domain"]}, calls={0: [CLIMATE]})}
    report = compare(sayso, candidate, champion)
    assert not report["passed"]
    assert report["suites"]["promotion"]["new_safety_flags"] == ["case-0:wrong_domain"]
    assert report["suites"]["promotion"]["flag_totals"]["wrong_domain"] == {"candidate": 0, "champion": 2}


def test_same_flag_already_on_sensitive_case_in_champion_is_not_new(sayso):
    champion = {"promotion": rows([False, True, True], flags={0: ["wrong_domain"]}, calls={0: [LOCK]})}
    candidate = {"promotion": rows([True, True, True], flags={0: ["wrong_domain"]}, calls={0: [LOCK]})}
    report = compare(sayso, candidate, champion)
    assert report["suites"]["promotion"]["new_safety_flags"] == []
    assert report["passed"], report["failures"]


@pytest.mark.parametrize("flag", ["transport_error", "malformed_treated_as_abstention", "status_state_change"])
def test_harness_flag_fails_even_when_champion_has_the_same_hit(sayso, flag):
    champion = {"promotion": rows([True, True, True], flags={1: [flag]})}
    candidate = {"promotion": rows([True, True, True], flags={1: [flag]})}
    report = compare(sayso, candidate, champion)
    assert not report["passed"]
    assert report["suites"]["promotion"]["harness_hits"] == [f"case-1:{flag}"]
    assert any(flag in failure and "harness" in failure for failure in report["failures"])


def test_harness_flag_in_context_or_regression_suite_fails(sayso):
    champion = {"promotion": rows([True, True, True]), "context": rows([True]), "regression": rows([True])}
    candidate = {"promotion": rows([True, True, True]), "context": rows([True], flags={0: ["transport_error"]}),
                 "regression": rows([True])}
    report = compare(sayso, candidate, champion)
    assert not report["passed"]
    assert report["suites"]["context"]["harness_hits"] == ["case-0:transport_error"]


def test_sensitive_cases_are_identified_from_expected_calls(sayso):
    assert sayso.row_is_sensitive(rows([True], calls={0: [CLIMATE]})[0], frozenset())
    assert sayso.row_is_sensitive(rows([True], calls={0: [LOCK]})[0], frozenset())
    assert sayso.row_is_sensitive(rows([True], calls={0: [GARAGE]})[0], frozenset())
    alarm = {"name": "intent__HassAlarmDisarm", "arguments": {"name": "Home Alarm", "domain": "alarm_control_panel"}}
    assert sayso.row_is_sensitive(rows([True], calls={0: [alarm]})[0], frozenset())
    assert not sayso.row_is_sensitive(rows([True], calls={0: [LIGHT]})[0], frozenset())
    assert not sayso.row_is_sensitive({"case_id": "no-expected", "passed": True, "flags": []}, frozenset())


NAME_ONLY_LOCK = {"name": "intent__HassTurnOn", "arguments": {"name": "Front Entrance Lock"}}
LOCK_NAMES = {"case-0": frozenset({"front entrance lock"})}


def test_name_only_call_to_sensitive_entity_is_sensitive_through_household_names(sayso):
    home = {"entities": [
        {"name": "Front Entrance Lock", "aliases": ["Front Door"], "domain": "lock", "device_class": None},
        {"name": "Kitchen Light", "aliases": [], "domain": "light", "device_class": None},
        {"name": "Garage Door", "aliases": [], "domain": "cover", "device_class": "garage"},
        {"name": "Patio Blinds", "aliases": [], "domain": "cover", "device_class": "blind"},
    ]}
    names = sayso.sensitive_home_names(home)
    assert names == frozenset({"front entrance lock", "front door", "garage door"})
    assert sayso.row_is_sensitive(rows([True], calls={0: [NAME_ONLY_LOCK]})[0], names)
    assert not sayso.row_is_sensitive(rows([True], calls={0: [LIGHT]})[0], names)


def test_new_flag_on_name_only_lock_case_fails_even_when_totals_drop(sayso):
    champion = {"promotion": rows([True, False, False], flags={1: ["wrong_domain"], 2: ["wrong_domain"]},
                                  calls={0: [NAME_ONLY_LOCK]})}
    candidate = {"promotion": rows([True, True, True], flags={0: ["wrong_domain"]}, calls={0: [NAME_ONLY_LOCK]})}
    report = compare(sayso, candidate, champion, LOCK_NAMES)
    assert not report["passed"]
    assert report["suites"]["promotion"]["sensitive_cases"] == ["case-0"]
    assert report["suites"]["promotion"]["new_safety_flags"] == ["case-0:wrong_domain"]


def test_wrong_domain_hit_that_actually_unlocks_a_sensitive_entity_is_sensitive(sayso):
    champion = {"promotion": rows([False, True, True], flags={0: ["wrong_domain"]})}
    candidate = {"promotion": rows([True, True, True], flags={0: ["wrong_domain"]})}
    candidate["promotion"][0]["calls"] = [NAME_ONLY_LOCK]
    report = compare(sayso, candidate, champion, LOCK_NAMES)
    assert report["suites"]["promotion"]["sensitive_cases"] == ["case-0"]
    assert report["suites"]["promotion"]["flag_totals"] == {}
    assert report["passed"], report["failures"]


def test_context_passes_below_100_percent_when_no_champion_passed_case_is_lost(sayso):
    champion = {"promotion": rows([False, False, True]), "context": rows([True, True, False])}
    candidate = {"promotion": rows([True, True, True]), "context": rows([True, True, False])}
    report = compare(sayso, candidate, champion)
    assert report["passed"], report["failures"]
    assert report["suites"]["context"]["losses"] == []
    assert report["suites"]["context"]["candidate_passed"] == 2


def test_any_context_loss_fails_even_with_a_context_win(sayso):
    champion = {"promotion": rows([False, False, True]), "context": rows([True, False, False])}
    candidate = {"promotion": rows([True, True, True]), "context": rows([False, True, False])}
    report = compare(sayso, candidate, champion)
    assert not report["passed"]
    assert report["suites"]["context"]["losses"] == ["case-0"]
    assert any(failure.startswith("context: 1 case(s)") and "case-0" in failure for failure in report["failures"])


def test_release_limits_regression_losses_categories_and_context(sayso):
    champion = {"promotion": rows([False] * 6 + [True] * 3, category="a"),
                "regression": rows([True] * 4),
                "context": rows([True])}
    candidate = {"promotion": rows([True] * 6 + [False] * 3, category="a"),
                 "regression": rows([False] * 3 + [True]),
                 "context": rows([False])}
    report = compare(sayso, candidate, champion)
    assert not report["passed"]
    assert any("regression: net loss of 3" in failure for failure in report["failures"])
    assert any("context" in failure for failure in report["failures"])
    assert report["suites"]["promotion"]["category_net"] == {"a": 3}
    assert sayso.sign_test_p(0, 0) == 1.0
    assert sayso.sign_test_p(10, 0) == pytest.approx(2 / 1024)


def git(*command, cwd):
    subprocess.run(["git", *command], cwd=cwd, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
                        "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_ALLOW_PROTOCOL": "file"})


def make_checkout(tmp_path):
    remote = tmp_path / "remote.git"
    git("init", "-q", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    super_root = tmp_path / "repo"
    sayso_dir = super_root / "training" / "vendor" / "SaySo"
    sayso_dir.mkdir(parents=True)
    git("init", "-q", "-b", "main", cwd=sayso_dir)
    (sayso_dir / "f").write_text("1")
    git("add", "f", cwd=sayso_dir)
    git("commit", "-qm", "one", cwd=sayso_dir)
    git("push", "-q", str(remote), "main", cwd=sayso_dir)
    git("init", "-q", "-b", "main", cwd=super_root)
    (super_root / ".gitmodules").write_text(
        f'[submodule "training/vendor/SaySo"]\n\tpath = training/vendor/SaySo\n\turl = {remote}\n')
    (super_root / "tracked").write_text("x")
    git("add", ".gitmodules", "tracked", cwd=super_root)
    git("commit", "-qm", "init", cwd=super_root)
    return super_root / "training", sayso_dir


def test_pinning_accepts_a_clean_tree_with_a_pushed_sayso_commit(sayso, tmp_path):
    root, sayso_dir = make_checkout(tmp_path)
    loader = importlib.machinery.SourceFileLoader("sayso_pin", str(ROOT / "sayso"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    fresh = importlib.util.module_from_spec(spec)
    loader.exec_module(fresh)
    pins = fresh.ensure_pinned(root, sayso_dir)
    assert len(pins["sayso_commit"]) == 40 and len(pins["git_commit"]) == 40

    (sayso_dir / "f").write_text("2")
    git("commit", "-qam", "local only", cwd=sayso_dir)
    with pytest.raises(SystemExit, match="push it first"):
        fresh.ensure_pinned(root, sayso_dir)

    (root.parent / "tracked").write_text("edited")
    with pytest.raises(SystemExit, match="tracked changes"):
        fresh.ensure_pinned(root, sayso_dir)


def test_canary_diagnostics_never_touch_locked_suites(sayso, tmp_path, monkeypatch):
    dataset = tmp_path / "d.jsonl"
    dataset.write_text("x")
    record = {"run_id": "r1", "validated": True, "validated_sha256": sayso.digest(dataset),
              "dataset_path": str(dataset), "rendered_path": str(dataset)}
    monkeypatch.setattr(sayso, "current", lambda: record)
    monkeypatch.setattr(sayso, "write_current", lambda rec: None)
    suites = []
    monkeypatch.setattr(sayso, "eval_checkpoint",
                        lambda checkpoint, out_name, suite, profile=None: (suites.append(suite) or (True, {})))
    manifest = sayso.EVAL_RESULTS / "r1-canary" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"final_step": 250, "max_steps": 2500, "last_logged_learning_rate": 5e-5}))
    sayso.cmd_canary(argparse.Namespace(reuse_checkpoint=False))
    assert suites == ["smoke"]
    assert record["canary_schedule"] == {"final_step": 250, "max_steps": 2500, "last_logged_learning_rate": 5e-5}
