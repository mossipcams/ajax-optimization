from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "blind_label_check.py"
SPEC = importlib.util.spec_from_file_location("blind_label_check", SCRIPT)
assert SPEC and SPEC.loader
blc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(blc)


@pytest.fixture(autouse=True)
def blind_key(monkeypatch):
    monkeypatch.setenv("BLIND_KEY", "test-key")


def assistant_tool_call(name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "train_on_turn": True,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        ],
    }


def single_turn_row(gold: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "system prompt", "train_on_turn": False},
            {"role": "user", "content": "turn on the pantry fan", "train_on_turn": False},
            gold,
            {
                "role": "tool",
                "content": "{}",
                "train_on_turn": False,
                "tool_call_id": "call_1",
            },
            {"role": "assistant", "content": "Done.", "train_on_turn": True},
        ],
        "tools": [],
        "metadata": {"family": "ordinary", "capability": "fans"},
    }


def multi_turn_row() -> dict:
    return {
        "messages": [
            {"role": "system", "content": "system prompt", "train_on_turn": False},
            {"role": "user", "content": "what is the temperature", "train_on_turn": False},
            {
                "role": "assistant",
                "content": "It is 21 degrees.",
                "train_on_turn": True,
            },
            {"role": "user", "content": "turn on the pantry fan", "train_on_turn": False},
            assistant_tool_call("HassTurnOn", {"name": "Pantry Extractor", "area": "Pantry"}),
            {
                "role": "tool",
                "content": "{}",
                "train_on_turn": False,
                "tool_call_id": "call_1",
            },
            {"role": "assistant", "content": "Done.", "train_on_turn": True},
        ],
        "tools": [],
        "metadata": {"family": "follow_up", "capability": "fans"},
    }


def fake_complete(message: dict):
    def complete(**kwargs):
        assert "train_on_turn" not in json.dumps(kwargs["messages"])
        return message

    return complete


def test_agreeing_tool_call(tmp_path):
    gold = assistant_tool_call("HassTurnOn", {"name": "Pantry Extractor", "area": "Pantry"})
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps(single_turn_row(gold)) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    code = blc.run_check(
        str(corpus),
        "http://example.invalid/v1",
        "teacher",
        "BLIND_KEY",
        1,
        0,
        str(out),
        complete=fake_complete(gold),
    )
    assert code == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["row_index"] == 0
    assert record["family"] == "ordinary"
    assert record["capability"] == "fans"
    assert record["last_user"] == "turn on the pantry fan"
    assert record["agree_kind"] is True
    assert record["agree_target"] is True
    assert record["agree_exact"] is True
    assert "error" not in record


def test_wrong_target_tool_call(tmp_path):
    gold = assistant_tool_call("HassTurnOn", {"name": "Pantry Extractor", "area": "Pantry"})
    teacher = assistant_tool_call("HassTurnOn", {"name": "Office Extractor", "area": "Office"})
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps(single_turn_row(gold)) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    code = blc.run_check(
        str(corpus),
        "http://example.invalid/v1",
        "teacher",
        "BLIND_KEY",
        1,
        0,
        str(out),
        complete=fake_complete(teacher),
    )
    assert code == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["agree_kind"] is True
    assert record["agree_target"] is False
    assert record["agree_exact"] is False


def test_text_against_tool_call(tmp_path):
    gold = assistant_tool_call("HassTurnOn", {"name": "Pantry Extractor", "area": "Pantry"})
    teacher = {"role": "assistant", "content": "I cannot do that.", "train_on_turn": True}
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps(single_turn_row(gold)) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    code = blc.run_check(
        str(corpus),
        "http://example.invalid/v1",
        "teacher",
        "BLIND_KEY",
        1,
        0,
        str(out),
        complete=fake_complete(teacher),
    )
    assert code == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["agree_kind"] is False
    assert record["agree_target"] is False
    assert record["agree_exact"] is False


def test_multi_turn_decision_after_last_user(tmp_path):
    row = multi_turn_row()
    gold = row["messages"][4]
    teacher = assistant_tool_call("HassTurnOn", {"name": "Pantry Extractor", "area": "Pantry"})
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps(row) + "\n", encoding="utf-8")
    seen: list[dict] = []

    def complete(**kwargs):
        seen.extend(kwargs["messages"])
        return teacher

    out = tmp_path / "out.jsonl"
    code = blc.run_check(
        str(corpus),
        "http://example.invalid/v1",
        "teacher",
        "BLIND_KEY",
        1,
        0,
        str(out),
        complete=complete,
    )
    assert code == 0
    assert [message["role"] for message in seen] == ["system", "user", "assistant", "user"]
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["family"] == "follow_up"
    assert record["last_user"] == "turn on the pantry fan"
    assert record["agree_kind"] is True
    assert record["agree_target"] is True
    assert record["agree_exact"] is True


def test_errored_request_recorded(tmp_path):
    gold = assistant_tool_call("HassTurnOn", {"name": "Pantry Extractor", "area": "Pantry"})
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps(single_turn_row(gold)) + "\n", encoding="utf-8")
    attempts = []

    def complete(**kwargs):
        attempts.append(kwargs)
        raise TimeoutError("boom")

    out = tmp_path / "out.jsonl"
    code = blc.run_check(
        str(corpus),
        "http://example.invalid/v1",
        "teacher",
        "BLIND_KEY",
        1,
        0,
        str(out),
        complete=complete,
    )
    assert code == 0
    assert len(attempts) == 3
    record = json.loads(out.read_text(encoding="utf-8"))
    assert "TimeoutError" in record["error"]
    assert "agree_kind" not in record


def test_exit_codes(tmp_path, monkeypatch):
    gold = assistant_tool_call("HassTurnOn", {"name": "Pantry Extractor", "area": "Pantry"})
    wrong = assistant_tool_call("HassTurnOn", {"name": "Office Extractor", "area": "Office"})
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps(single_turn_row(gold)) + "\n", encoding="utf-8")
    monkeypatch.setenv("BLIND_KEY", "***")
    out = tmp_path / "out.jsonl"
    args = (str(corpus), "http://example.invalid/v1", "teacher", "BLIND_KEY", 1, 0, str(out))
    assert blc.run_check(*args, min_agreement=0.5, complete=fake_complete(wrong)) == 1
    assert blc.run_check(*args, min_agreement=0.5, complete=fake_complete(gold)) == 0
    assert blc.run_check(*args, min_agreement=1.5, complete=fake_complete(gold)) == 1


def test_sample_rows_reproducible(tmp_path):
    rows = [
        {"messages": [], "tools": [], "metadata": {"family": "ordinary"}},
        {"messages": [], "tools": [], "metadata": {"family": "junk"}},
        {"messages": [], "tools": [], "metadata": {"family": "area"}},
        {"messages": [], "tools": [], "metadata": {"family": "status"}},
        {"messages": [], "tools": [], "metadata": {"family": "aliases"}},
    ]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    first = blc.sample_rows(str(corpus), 3, 7)
    second = blc.sample_rows(str(corpus), 3, 7)
    other = blc.sample_rows(str(corpus), 3, 8)
    assert first == second
    assert len(first) == 3
    assert [index for index, _ in first] == sorted(index for index, _ in first)
    assert {row["metadata"]["family"] for _, row in other} <= {"ordinary", "junk", "area", "status", "aliases"}