#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from typing import Any, Callable

MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id")
TOOL_CALL_KEYS = ("id", "type", "function")
FUNCTION_KEYS = ("name", "arguments")
RETRIES = 2


def sample_rows(path: str, count: int, seed: int) -> list[tuple[int, dict[str, Any]]]:
    rng = random.Random(seed)
    reservoir: list[tuple[int, str]] = []
    with open(path, encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            if len(reservoir) < count:
                reservoir.append((index, line))
            else:
                slot = rng.randrange(index + 1)
                if slot < count:
                    reservoir[slot] = (index, line)
    return [(index, json.loads(line)) for index, line in sorted(reservoir)]


def clean_message(message: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key in MESSAGE_KEYS:
        if key not in message:
            continue
        value = message[key]
        if key == "tool_calls":
            value = [clean_tool_call(call) for call in value]
        cleaned[key] = value
    return cleaned


def clean_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key in TOOL_CALL_KEYS:
        if key == "function":
            function = call.get(key) or {}
            cleaned[key] = {name: function[name] for name in FUNCTION_KEYS if name in function}
        elif key in call:
            cleaned[key] = call[key]
    return cleaned


def decision_index(messages: list[dict[str, Any]]) -> int | None:
    last_user = -1
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            last_user = index
    for index in range(last_user + 1, len(messages)):
        if messages[index].get("role") == "assistant":
            return index
    return None


def last_user_text(messages: list[dict[str, Any]]) -> str:
    text = ""
    for message in messages:
        if message.get("role") == "user":
            text = str(message.get("content") or "")
    return text


def parse_arguments(arguments: Any) -> Any:
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except ValueError:
            return None
    return arguments


def decision(message: dict[str, Any]) -> dict[str, Any]:
    calls = message.get("tool_calls")
    if calls:
        parsed = []
        for call in calls:
            function = call.get("function") or {}
            parsed.append(
                {
                    "name": function.get("name"),
                    "arguments": parse_arguments(function.get("arguments")),
                }
            )
        return {"kind": "tool_calls", "calls": parsed, "content": ""}
    return {"kind": "text", "calls": [], "content": str(message.get("content") or "").strip()}


def canonical(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: canonical(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        unique: dict[str, Any] = {}
        for item in value:
            item_canonical = canonical(item)
            unique[json.dumps(item_canonical, sort_keys=True, default=str)] = item_canonical
        return sorted(unique.values(), key=lambda item: json.dumps(item, sort_keys=True, default=str))
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(canonical(value), sort_keys=True, default=str)


def target_match(gold: dict[str, Any], teacher: dict[str, Any]) -> bool:
    if gold["kind"] == "text":
        return True
    gold_calls, teacher_calls = gold["calls"], teacher["calls"]
    if len(gold_calls) != len(teacher_calls):
        return False
    for gold_call, teacher_call in zip(gold_calls, teacher_calls):
        if str(gold_call["name"] or "").casefold() != str(teacher_call["name"] or "").casefold():
            return False
        gold_args = gold_call["arguments"] if isinstance(gold_call["arguments"], dict) else {}
        teacher_args = teacher_call["arguments"] if isinstance(teacher_call["arguments"], dict) else {}
        for key in ("name", "area"):
            gold_value, teacher_value = gold_args.get(key), teacher_args.get(key)
            if gold_value is None or teacher_value is None:
                if gold_value != teacher_value:
                    return False
            elif str(gold_value).casefold() != str(teacher_value).casefold():
                return False
    return True


def exact_match(gold: dict[str, Any], teacher: dict[str, Any]) -> bool:
    if gold["kind"] == "text":
        return True
    for gold_call, teacher_call in zip(gold["calls"], teacher["calls"]):
        if gold_call["arguments"] is None or teacher_call["arguments"] is None:
            return False
        if canonical_json(gold_call["arguments"]) != canonical_json(teacher_call["arguments"]):
            return False
    return True


def http_complete(
    url: str,
    model: str,
    api_key: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_tokens: int | None,
    timeout: float,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body: dict[str, Any] = {"model": model, "temperature": 0, "messages": messages}
    if tools:
        body["tools"] = tools
    if max_tokens:
        body["max_tokens"] = max_tokens
    request = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload["choices"][0]["message"]


def complete_with_retries(complete: Callable[..., dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    last_error: Exception | None = None
    for _ in range(RETRIES + 1):
        try:
            return complete(**kwargs)
        except Exception as error:
            last_error = error
    assert last_error is not None
    raise last_error


def check_row(
    index: int,
    row: dict[str, Any],
    complete: Callable[..., dict[str, Any]],
    url: str,
    model: str,
    api_key: str,
    max_tokens: int | None,
    timeout: float,
) -> dict[str, Any]:
    metadata = row.get("metadata") or {}
    messages = row.get("messages") or []
    record: dict[str, Any] = {
        "row_index": index,
        "family": metadata.get("family"),
        "capability": metadata.get("capability"),
        "last_user": last_user_text(messages),
    }
    point = decision_index(messages)
    if point is None:
        record["error"] = "no assistant turn after the last user turn"
        return record
    gold = decision(messages[point])
    record["gold"] = gold
    context = [clean_message(message) for message in messages[:point]]
    try:
        teacher_message = complete_with_retries(
            complete,
            url=url,
            model=model,
            api_key=api_key,
            messages=context,
            tools=row.get("tools") or [],
            max_tokens=max_tokens,
            timeout=timeout,
        )
        teacher = decision(teacher_message)
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
        return record
    record["teacher"] = teacher
    agree_kind = gold["kind"] == teacher["kind"]
    agree_target = agree_kind and target_match(gold, teacher)
    record["agree_kind"] = agree_kind
    record["agree_target"] = agree_target
    record["agree_exact"] = agree_target and exact_match(gold, teacher)
    return record


def rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def summarize(records: list[dict[str, Any]]) -> tuple[dict[str, float], int]:
    evaluated = [record for record in records if "error" not in record]
    total = len(evaluated)
    kind = sum(bool(record["agree_kind"]) for record in evaluated)
    target = sum(bool(record["agree_target"]) for record in evaluated)
    exact = sum(bool(record["agree_exact"]) for record in evaluated)
    rates = {
        "agree_kind": rate(kind, total),
        "agree_target": rate(target, total),
        "agree_exact": rate(exact, total),
    }
    return rates, total


def print_report(records: list[dict[str, Any]], rates: dict[str, float], evaluated: int) -> None:
    errors = len(records) - evaluated
    print(f"sampled rows: {len(records)}  evaluated: {evaluated}  errors: {errors}")
    print(
        "agree_kind: {kind} ({kind_rate:.3f})  "
        "agree_target: {target} ({target_rate:.3f})  "
        "agree_exact: {exact} ({exact_rate:.3f})".format(
            kind=sum(bool(r["agree_kind"]) for r in records if "error" not in r),
            kind_rate=rates["agree_kind"],
            target=sum(bool(r["agree_target"]) for r in records if "error" not in r),
            target_rate=rates["agree_target"],
            exact=sum(bool(r["agree_exact"]) for r in records if "error" not in r),
            exact_rate=rates["agree_exact"],
        )
    )
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_family[str(record.get("family"))].append(record)
    print("by family:")
    for family in sorted(by_family):
        family_records = by_family[family]
        family_rates, family_evaluated = summarize(family_records)
        print(
            f"  {family}: rows={len(family_records)} evaluated={family_evaluated} "
            f"kind={family_rates['agree_kind']:.3f} "
            f"target={family_rates['agree_target']:.3f} "
            f"exact={family_rates['agree_exact']:.3f}"
        )
    grid: dict[tuple[str, str], int] = Counter(
        (r["gold"]["kind"], r["teacher"]["kind"]) for r in records if "error" not in r
    )
    print("gold kind x teacher kind:")
    kinds = ("tool_calls", "text")
    print("                 " + "".join(f"{teacher:>12}" for teacher in kinds))
    for gold_kind in kinds:
        cells = "".join(f"{grid.get((gold_kind, teacher), 0):>12}" for teacher in kinds)
        print(f"  {gold_kind:<14}" + cells)


def write_records(path: str, records: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_check(
    corpus: str,
    url: str,
    model: str,
    api_key_env: str,
    sample: int,
    seed: int,
    out: str,
    min_agreement: float | None = None,
    max_tokens: int | None = None,
    timeout: float = 600.0,
    complete: Callable[..., dict[str, Any]] | None = None,
) -> int:
    api_key = os.environ.get(api_key_env, "") if api_key_env else ""
    if not api_key:
        print(f"environment variable {api_key_env or '(none)'} is unset or empty", file=sys.stderr)
        return 2
    if complete is None:
        complete = http_complete
    sampled = sample_rows(corpus, sample, seed)
    records = []
    for index, row in sampled:
        records.append(check_row(index, row, complete, url, model, api_key, max_tokens, timeout))
    rates, evaluated = summarize(records)
    write_records(out, records)
    print_report(records, rates, evaluated)
    if min_agreement is not None and rates["agree_target"] < min_agreement:
        print(
            f"FAIL: agree_target rate {rates['agree_target']:.3f} is below --min-agreement {min_agreement}",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Send rendered prompts of sampled corpus rows to a teacher model and report "
        "agreement with the gold labels."
    )
    parser.add_argument("corpus", help="training corpus JSONL file")
    parser.add_argument("--endpoint", required=True, help="base URL of the chat completions server")
    parser.add_argument("--model", required=True, help="model name for the teacher")
    parser.add_argument("--api-key-env", required=True, help="environment variable holding the API key")
    parser.add_argument("--sample", type=int, required=True, help="number of rows to sample")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument("--out", required=True, help="output JSONL path")
    parser.add_argument("--min-agreement", type=float, default=None, help="fail if agree_target rate is below this")
    parser.add_argument("--max-tokens", type=int, default=None, help="cap teacher completion tokens")
    parser.add_argument("--timeout", type=float, default=600.0, help="per-request timeout in seconds")
    args = parser.parse_args(argv)
    return run_check(
        args.corpus,
        args.endpoint,
        args.model,
        args.api_key_env,
        args.sample,
        args.seed,
        args.out,
        args.min_agreement,
        args.max_tokens,
        args.timeout,
    )


if __name__ == "__main__":
    sys.exit(main())