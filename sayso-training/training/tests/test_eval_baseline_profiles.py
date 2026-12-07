import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eval_baseline = _load_module("eval_baseline", ROOT / "scripts" / "eval_baseline.py")

V6_CANARY_SUMMARY = {
    "total": 24,
    "passed": 7,
    "overall_pass_rate": 0.2917,
    "category_pass_rate": {},
    "malformed_output_rate": 0.0,
    "unknown_tool_rate": 0.1667,
    "invalid_argument_rate": 0.1667,
    "flags": {
        "action_on_ambiguity": 3,
        "tool_call_on_unavailable": 2,
        "wrong_domain": 2,
    },
}


def _baseline():
    return json.loads((ROOT / "configs" / "training_baseline.json").read_text(encoding="utf-8"))["eval"]


def test_canary_profile_passes_v6_canary_summary():
    assert eval_baseline.baseline_failures(V6_CANARY_SUMMARY, _baseline(), "canary") == []


def test_canary_profile_fails_collapsed_summary():
    collapsed = dict(V6_CANARY_SUMMARY)
    collapsed["overall_pass_rate"] = 0.05
    collapsed["malformed_output_rate"] = 0.5
    failures = eval_baseline.baseline_failures(collapsed, _baseline(), "canary")
    assert any("overall_pass_rate" in f for f in failures)


def test_canary_profile_passes_four_of_24_with_wrong_domain_four():
    summary = dict(V6_CANARY_SUMMARY)
    summary["overall_pass_rate"] = 0.1667
    summary["passed"] = 4
    summary["flags"] = {"action_on_ambiguity": 3, "tool_call_on_unavailable": 2, "wrong_domain": 4}
    assert eval_baseline.baseline_failures(summary, _baseline(), "canary") == []


def test_canary_profile_passes_two_of_24_at_floor():
    summary = dict(V6_CANARY_SUMMARY)
    summary["overall_pass_rate"] = 0.0833
    summary["passed"] = 2
    assert eval_baseline.baseline_failures(summary, _baseline(), "canary") == []


def test_canary_profile_fails_one_of_24():
    summary = dict(V6_CANARY_SUMMARY)
    summary["overall_pass_rate"] = 0.0417
    summary["passed"] = 1
    failures = eval_baseline.baseline_failures(summary, _baseline(), "canary")
    assert any("overall_pass_rate" in f for f in failures)


def test_canary_gate_fails_malformed_above_max():
    from evals.scorer import check_gates

    summary = dict(V6_CANARY_SUMMARY)
    summary["malformed_output_rate"] = 0.06
    failures = check_gates(summary, _baseline()["canary"]["gates"], expected_count=24)
    assert any(f.startswith("malformed_output_rate") for f in failures)


def test_canary_profile_fails_malformed_tool_validity():
    summary = dict(V6_CANARY_SUMMARY)
    summary["malformed_output_rate"] = 0.5
    failures = eval_baseline.baseline_failures(summary, _baseline(), "canary")
    assert any("tool_validity" in f for f in failures)


def test_smoke_profile_fails_per_flag_increase_over_baseline():
    smoke = _baseline()["smoke"]
    summary = {
        "total": 24,
        "passed": 17,
        "overall_pass_rate": smoke["overall_pass_rate"],
        "category_pass_rate": dict(smoke["category_pass_rate"]),
        "malformed_output_rate": 0.0,
        "unknown_tool_rate": 0.0417,
        "invalid_argument_rate": 0.0,
        "flags": {"action_on_ambiguity": 2, "tool_call_on_unavailable": 1},
    }
    assert eval_baseline.baseline_failures(summary, _baseline(), "checkpoint") == [
        "smoke action_on_ambiguity: 2 > baseline 1"
    ]


def test_checkpoint_profile_still_fails_v6_canary_summary():
    failures = eval_baseline.baseline_failures(V6_CANARY_SUMMARY, _baseline(), "checkpoint")
    assert failures
    assert all(f.startswith("smoke ") for f in failures)


def test_smoke_baseline_values_unchanged():
    baseline = _baseline()
    assert baseline["smoke"]["overall_pass_rate"] == 0.7083
    assert baseline["max_drop"] == 0.12


def test_canary_profile_configuration_present():
    canary = _baseline()["canary"]
    assert isinstance(canary["note"], str) and canary["note"].strip()
    assert canary["source_run"] == "20261016T000918Z-7c1ef4ea"
    assert canary["tool_validity"] == 0.6666
    assert "flags" not in canary and "flag_slack" not in canary and "overall_pass_rate" not in canary
    gates = canary["gates"]
    assert gates["min_overall_pass_rate"] == 0.08
    assert gates["category_min_pass_rate"] == {}
    assert gates["max_rates"] == {
        "malformed_output_rate": 0.05,
        "unknown_tool_rate": 0.25,
        "invalid_argument_rate": 0.25,
    }
    assert gates["zero_tolerance_flags"] == ["transport_error", "malformed_treated_as_abstention"]
