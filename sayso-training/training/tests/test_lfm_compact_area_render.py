from __future__ import annotations

import json
from typing import Any

import pytest

from adapters import lfm
from evals import cases as eval_cases
from evals import runner
from generators.context import compact_home, emit_compact_row
from generators.rendering import render_example, scenario_to_spec
from generators.scenarios import build_scenario
from sayso_contract import area_context


def _emitted(utterance: str) -> dict[str, Any]:
    spec = scenario_to_spec(
        build_scenario(index=3, seed=20261208, capability="lights", operation="turn_on", home_size=12)
    )
    spec["utterance"] = utterance
    return {"home": spec["home"], "row": emit_compact_row(render_example(spec), "compact_area")}


class _RecordingTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: Any = None,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        self.calls.append({"messages": messages, "tools": tools, "add_generation_prompt": add_generation_prompt})
        if add_generation_prompt:
            return _body(messages) + "<gen>"
        return _body(messages[:-1]) + "<gen>" + _body(messages[-1:])


def _body(messages: list[dict[str, Any]]) -> str:
    return "".join(f"<{m['role']}>{m.get('content') or ''}</{m['role']}>" for m in messages)


def _runner_system_and_user(home: dict[str, Any], utterance: str, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    monkeypatch.setattr(runner, "load_home", lambda _household: home)
    case = eval_cases.Case(
        id="v23-render",
        category="lights",
        tags=(),
        household="fixture",
        utterance=utterance,
        unavailable=None,
        expected={"response_type": "action", "calls": [], "forbidden_entities": []},
        provenance={},
        source="test",
    )
    return runner.render_case(case, prompt_format="compact_area")["messages"]


def test_adapter_uses_saySo_tools_before_area_messages() -> None:
    assert lfm.tools_before_area_messages is area_context.tools_before_area_messages


@pytest.mark.parametrize("utterance", ["Turn on the kitchen lights.", "Turn off the lights."])
def test_render_supervised_turn_matches_saySo_runner_messages(
    utterance: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    emitted = _emitted(utterance)
    row = emitted["row"]
    runner_home = {**compact_home(emitted["home"]), "sayso_entity_area": emitted["home"].get("sayso_entity_area")}
    runner_messages = _runner_system_and_user(runner_home, utterance, monkeypatch)
    assert [{"role": m["role"], "content": m["content"]} for m in row["messages"][:2]] == runner_messages

    tokenizer = _RecordingTokenizer()
    monkeypatch.setattr(lfm, "_tokenizer", lambda _name: tokenizer)
    supervised = [i for i, m in enumerate(row["messages"]) if m["role"] == "assistant" and m.get("train_on_turn")]
    assert supervised
    for index in supervised:
        tokenizer.calls.clear()
        lfm.render_supervised_turn(row, index, model_name="fake")
        prompt_call = tokenizer.calls[1]
        assert prompt_call["add_generation_prompt"] is True
        prefix = [lfm._message_for_template(m) for m in row["messages"][:index]]
        tools = lfm._openai_tools_for_template(row["tools"])
        expected = area_context.tools_before_area_messages(prefix, tools)
        assert prompt_call["messages"] == expected
        assert prompt_call["tools"] is None
        assert tokenizer.calls[0]["tools"] is None

        system = prompt_call["messages"][0]["content"]
        assert system.count("List of tools:") == 1
        assert system.index("List of tools:") < system.index("\nArea context:\n")
        listed = system.split("List of tools: ", 1)[1].split("\n", 1)[0]
        assert json.loads(listed) == tools


def test_rendered_tool_list_is_single_json_block_before_area_context(monkeypatch: pytest.MonkeyPatch) -> None:
    emitted = _emitted("Turn on the kitchen lights.")
    row = emitted["row"]
    tokenizer = _RecordingTokenizer()
    monkeypatch.setattr(lfm, "_tokenizer", lambda _name: tokenizer)
    lfm.render_supervised_turn(row, 2, model_name="fake")
    system = tokenizer.calls[1]["messages"][0]["content"]
    assert system.count("List of tools:") == 1
    assert system.index("List of tools:") < system.index("Area context:")
    assert "List of tools: [" + ", ".join(
        json.dumps(tool, ensure_ascii=False) for tool in lfm._openai_tools_for_template(row["tools"])
    ) + "]" in system
