#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id")
TOOL_CALL_KEYS = ("id", "type", "function")
FUNCTION_KEYS = ("name", "arguments")
RETRIES = 2
ANTHROPIC_MAX_TOKENS = 4096
DEFAULT_RECIPE = "training/configs/generation/smoke.yaml"
RULES_SOURCES = (
    "training/generators/audit.py",
    "training/adapters/schema.py",
    "training/generators/validation.py",
)
MAX_SOURCE_CHARS = 20000
MAX_SLOT_INDEX = 1000000
MAX_SLOT_ATTEMPT = 63
MIN_HOME_SIZE = 4
MAX_HOME_SIZE = 64
SLOT_KEYS = ("index", "capability", "operation", "attempt", "home_size")

DISCOVER_SYSTEM = (
    "You audit the correctness of the SaySo home-assistant training corpus generator. "
    "You are given fixed rule text describing the pinned tool contract and the validation gates. "
    "You never execute code and you never edit files. Propose bounded synthetic generator inputs "
    "that you believe could expose a correctness defect. Each input is an object with exactly the "
    "keys slot and note. The slot object may contain only the keys index, capability, operation, "
    "attempt, and home_size. index is an integer in [0, 1000000). capability and operation name one "
    "slot of the pinned capability registry: operation must be a trainable operation of that "
    "capability. attempt is an optional integer in [0, 63]. home_size is an optional integer in "
    "[4, 64]. The tool runs the real generator on each input locally and checks the rendered rows "
    "with the repository's own post-render validation and pinned tool-contract checks. Do not "
    "propose fully rendered rows, corpus edits, gate changes, code, or commands; a proposal is only "
    "useful if the real generator can act on it. Respond with a JSON array only; each element is an "
    "object with exactly the keys slot and note."
)
DISCOVER_USER = "Fixed rules:\n\n{rules}\n\nPropose at most {budget} candidate generator slots as a JSON array."


def is_anthropic_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return (
        host == "anthropic.com"
        or host.endswith(".anthropic.com")
        or host == "claude.com"
        or host.endswith(".claude.com")
    )


COMPOSITION_KEYS = ("anyOf", "oneOf", "allOf")
ROOT_DEF = "anthropic_root"


def anthropic_parameters(schema: dict[str, Any]) -> dict[str, Any]:
    moved = {key: schema[key] for key in (*COMPOSITION_KEYS, "$ref") if key in schema}
    if not any(key in moved for key in COMPOSITION_KEYS):
        return schema
    existing = schema.get("$defs")
    existing_defs = existing if isinstance(existing, dict) else {}
    name = ROOT_DEF
    suffix = 1
    while name in existing_defs:
        suffix += 1
        name = f"{ROOT_DEF}_{suffix}"
    root = {key: value for key, value in schema.items() if key not in moved}
    root["$defs"] = {**existing_defs, name: moved}
    root["$ref"] = f"#/$defs/{name}"
    return root


def anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        parameters = function.get("parameters") if isinstance(function, dict) else None
        if (
            not isinstance(function, dict)
            or not isinstance(parameters, dict)
            or not any(key in parameters for key in COMPOSITION_KEYS)
        ):
            converted.append(tool)
            continue
        converted_tool = dict(tool)
        converted_function = dict(function)
        converted_function["parameters"] = anthropic_parameters(parameters)
        converted_tool["function"] = converted_function
        converted.append(converted_tool)
    return converted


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
    send_sampling: bool | None = None,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    anthropic = is_anthropic_url(url) if send_sampling is None else not send_sampling
    body: dict[str, Any] = {"model": model}
    if not anthropic:
        body["temperature"] = 0
    if anthropic and not max_tokens:
        max_tokens = ANTHROPIC_MAX_TOKENS
    body["messages"] = messages
    if tools:
        body["tools"] = anthropic_tools(tools) if anthropic else tools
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
    choice = payload["choices"][0]
    message = choice["message"]
    if isinstance(message, dict) and choice.get("finish_reason") is not None:
        message["finish_reason"] = choice["finish_reason"]
    return message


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
    send_sampling: bool | None = None,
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
        request_kwargs: dict[str, Any] = {
            "url": url,
            "model": model,
            "api_key": api_key,
            "messages": context,
            "tools": row.get("tools") or [],
            "max_tokens": max_tokens,
            "timeout": timeout,
        }
        if send_sampling is not None:
            request_kwargs["send_sampling"] = send_sampling
        teacher_message = complete_with_retries(complete, **request_kwargs)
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
    send_sampling: bool | None = None,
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
        records.append(check_row(index, row, complete, url, model, api_key, max_tokens, timeout, send_sampling))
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


def load_validators() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    training = root / "training"
    if str(training) not in sys.path:
        sys.path.insert(0, str(training))
    from generators import capability_registry, deduplication, pipeline, row_generation, validation
    from generators.config import GeneratorConfig

    return {
        "root": root,
        "capability_registry": capability_registry,
        "dedup": deduplication,
        "pipeline": pipeline,
        "row_generation": row_generation,
        "validation": validation,
        "config": GeneratorConfig,
    }


def default_rules_paths() -> list[Path]:
    root = Path(__file__).resolve().parents[2]
    return [root / name for name in RULES_SOURCES]


def load_rules(paths: list[str] | None) -> str | None:
    parts = []
    for raw in paths or default_rules_paths():
        path = Path(raw)
        if not path.is_file():
            print(f"cannot read rules file {raw}", file=sys.stderr)
            return None
        text = path.read_text(encoding="utf-8")
        if len(text) > MAX_SOURCE_CHARS:
            text = text[:MAX_SOURCE_CHARS]
        parts.append(f"=== {raw} ===\n{text}")
    return "\n\n".join(parts)


def guard_paths(outputs: dict[str, str | None], inputs: list[str]) -> str | None:
    resolved_inputs = {os.path.realpath(value) for value in inputs if value}
    seen: dict[str, str] = {}
    for label, value in outputs.items():
        if not value:
            continue
        path = os.path.realpath(value)
        if path in resolved_inputs:
            return f"{label} would overwrite an input file: {value}"
        if path in seen:
            return f"{label} and {seen[path]} point at the same file: {value}"
        seen[path] = label
    return None


def resolve_recipe(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        candidate = Path(__file__).resolve().parents[2] / path
        if candidate.is_file():
            return candidate
    return path.resolve()


def validate_slot(candidate: Any, validators: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(candidate, dict):
        return None, "candidate is not a JSON object"
    slot = candidate.get("slot")
    if not isinstance(slot, dict):
        return None, "candidate has no slot object"
    unknown = sorted(set(slot) - set(SLOT_KEYS))
    if unknown:
        return None, f"slot has unknown keys: {unknown}"
    registry = validators["capability_registry"]
    index = slot.get("index")
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < MAX_SLOT_INDEX:
        return None, "slot.index must be an integer in [0, 1000000)"
    capability = slot.get("capability")
    if not isinstance(capability, str) or capability not in registry.CAPABILITIES:
        return None, f"slot.capability must be one of {sorted(registry.CAPABILITIES)}"
    operations = {op.name for op in registry.trainable_operations(registry.CAPABILITIES[capability])}
    operation = slot.get("operation")
    if not isinstance(operation, str) or operation not in operations:
        return None, f"slot.operation must be a trainable operation of {capability}"
    normalized: dict[str, Any] = {"index": index, "capability": capability, "operation": operation}
    attempt = slot.get("attempt", 0)
    if not isinstance(attempt, int) or isinstance(attempt, bool) or not 0 <= attempt <= MAX_SLOT_ATTEMPT:
        return None, "slot.attempt must be an integer in [0, 63]"
    normalized["attempt"] = attempt
    home_size = slot.get("home_size", 16)
    if (
        not isinstance(home_size, int)
        or isinstance(home_size, bool)
        or not MIN_HOME_SIZE <= home_size <= MAX_HOME_SIZE
    ):
        return None, f"slot.home_size must be an integer in [{MIN_HOME_SIZE}, {MAX_HOME_SIZE}]"
    normalized["home_size"] = home_size
    return normalized, None


def generate_slot_row(slot: dict[str, Any], config: Any, validators: dict[str, Any]):
    rng = random.Random(f"blind_label_check:{config.seed}:{slot['index']}:{slot.get('attempt', 0)}")
    tracker = validators["dedup"].DuplicateTracker()
    return validators["row_generation"].generate_row(
        slot,
        config,
        rng,
        excluded=set(),
        dup_tracker=tracker,
        attempt=slot.get("attempt", 0),
    )


def evaluate_generated_row(row: dict[str, Any], config: Any, validators: dict[str, Any]) -> tuple[list[str], str | None]:
    validation = validators["validation"]
    pipeline = validators["pipeline"]
    defects: list[str] = []
    row_defect = validation.validate_serialized_row(
        row, token_budget=config.token_budget, tokenizer_model=config.tokenizer_model
    )
    if row_defect:
        defects.append(f"serialized_row:{row_defect}")
    rejection = pipeline._row_rejection(row)
    if rejection:
        defects.append(f"pipeline_rejection:{rejection}")
    return sorted(set(defects)), row_defect


def case_digest(case: dict[str, Any]) -> str:
    canonical = json.dumps(case, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def stored_case(record: dict[str, Any]) -> dict[str, Any]:
    return {key: record.get(key) for key in ("slot", "recipe", "seed", "rejection", "row")}


def cluster_records(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for record in records:
        case_id = str(record.get("case_id") or "unknown")
        defects = record.get("defects") or []
        key = ",".join(defects) if defects else str(record.get("reason") or record.get("stage") or "unconfirmed")
        groups[key].append(case_id)
    return dict(sorted(groups.items()))


def load_records(path: str) -> list[dict[str, Any]]:
    records = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as error:
            raise ValueError(f"{path}: line {number} is not valid JSON: {error}") from error
        if not isinstance(record, dict):
            raise ValueError(f"{path}: line {number} is not a JSON object")
        records.append(record)
    return records


def write_json(path: str, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def parse_candidates(content: str) -> list[Any] | None:
    start = min((value for value in (content.find("["), content.find("{")) if value >= 0), default=-1)
    end = max(content.rfind("]"), content.rfind("}"))
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(content[start : end + 1])
    except ValueError:
        return None
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        lists = [value for value in parsed.values() if isinstance(value, list)]
        if len(lists) == 1:
            return lists[0]
    return None


def run_discover(args: argparse.Namespace) -> int:
    complete = getattr(args, "complete", None) or http_complete
    api_key = os.environ.get(args.api_key_env or "", "")
    rules = load_rules(args.rules)
    if rules is None:
        return 2
    outputs = {
        "proposals": args.proposals,
        "confirmed": args.confirmed,
        "suspected": args.suspected,
        "clusters": args.clusters,
    }
    try:
        validators = load_validators()
    except Exception as error:
        print(f"cannot load repository validators: {error}", file=sys.stderr)
        return 2
    try:
        recipe = resolve_recipe(args.recipe)
        config = validators["config"].from_yaml(recipe, repo_root=validators["root"])
    except Exception as error:
        print(f"cannot load recipe {args.recipe}: {error}", file=sys.stderr)
        return 2
    if not config.synthetic_only:
        print(
            f"recipe is not synthetic_only; this audit does not read real homes: {args.recipe}",
            file=sys.stderr,
        )
        return 2
    rules_inputs = (
        [str(path) for path in args.rules] if args.rules else [str(path) for path in default_rules_paths()]
    )
    guard = guard_paths(outputs, rules_inputs + [str(recipe)])
    if guard:
        print(guard, file=sys.stderr)
        return 2
    messages = [
        {"role": "system", "content": DISCOVER_SYSTEM},
        {"role": "user", "content": DISCOVER_USER.format(rules=rules, budget=args.budget)},
    ]
    request_kwargs: dict[str, Any] = {
        "url": args.endpoint,
        "model": args.model,
        "api_key": api_key,
        "messages": messages,
        "tools": [],
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
    }
    if args.send_sampling is not None:
        request_kwargs["send_sampling"] = args.send_sampling
    try:
        message = complete_with_retries(complete, **request_kwargs)
    except Exception as error:
        print(f"discovery request failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    content = message.get("content") if isinstance(message, dict) else None
    candidates = parse_candidates(content if isinstance(content, str) else "")
    if candidates is None:
        finish = message.get("finish_reason") if isinstance(message, dict) else None
        detail = f" (provider finish_reason={finish})" if finish else ""
        print(
            f"discovery response contains no JSON candidate array{detail}; no case files written",
            file=sys.stderr,
        )
        return 1
    returned = len(candidates)
    candidates = candidates[: args.budget]
    proposals: list[dict[str, Any]] = []
    confirmed: list[dict[str, Any]] = []
    suspected: list[dict[str, Any]] = []
    for position, candidate in enumerate(candidates):
        slot, slot_error = validate_slot(candidate, validators)
        proposal: dict[str, Any] = {"position": position, "raw": candidate}
        if slot_error or slot is None:
            reason = slot_error or "invalid slot"
            proposal.update(verdict="input_invalid", reason=reason)
            suspected.append({"position": position, "stage": "input", "reason": reason, "raw": candidate})
            proposals.append(proposal)
            continue
        proposal["slot"] = slot
        try:
            row, rejection = generate_slot_row(slot, config, validators)
        except Exception as error:
            proposal.update(verdict="evaluation_error", reason=str(error))
            suspected.append(
                {"position": position, "stage": "generation", "reason": f"generator_error:{error}", "slot": slot}
            )
            proposals.append(proposal)
            continue
        if row is None:
            proposal.update(verdict="generation_rejected", reason=str(rejection))
            suspected.append(
                {
                    "position": position,
                    "stage": "generation",
                    "reason": f"generator_rejected:{rejection}",
                    "slot": slot,
                }
            )
            proposals.append(proposal)
            continue
        try:
            defects, row_defect = evaluate_generated_row(row, config, validators)
        except Exception as error:
            proposal.update(verdict="evaluation_error", reason=str(error))
            suspected.append(
                {"position": position, "stage": "evaluation", "reason": f"evaluation_error:{error}", "slot": slot}
            )
            proposals.append(proposal)
            continue
        case: dict[str, Any] = {
            "slot": slot,
            "recipe": str(recipe),
            "seed": config.seed,
            "rejection": None,
            "row": row,
        }
        case_id = case_digest(case)
        if defects:
            proposal.update(verdict="confirmed", reason=";".join(defects))
            confirmed.append(
                {
                    "status": "confirmed",
                    "case_id": case_id,
                    "position": position,
                    "defects": defects,
                    "row_defect": row_defect,
                    **stored_case(record=case),
                }
            )
        else:
            proposal.update(verdict="clean")
        proposals.append(proposal)
    if args.proposals:
        write_records(args.proposals, proposals)
    if args.confirmed:
        write_records(args.confirmed, confirmed)
    if args.suspected:
        write_records(args.suspected, suspected)
    if args.clusters:
        write_json(args.clusters, {"confirmed": cluster_records(confirmed)})
    print(
        f"candidates: {len(candidates)} of {returned} returned  evaluated: {len(proposals)}  "
        f"confirmed: {len(confirmed)}  suspected: {len(suspected)}"
    )
    if confirmed:
        print("confirmed case ids: " + " ".join(str(record["case_id"]) for record in confirmed))
    return 0


def replay_record(record: Any, validators: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(record, dict) or record.get("status") != "confirmed":
        return {"case_id": None, "verdict": "error", "reason": "record is not a confirmed case object"}
    case_id = record.get("case_id")
    slot = record.get("slot")
    if not isinstance(case_id, str) or not case_id or not isinstance(slot, dict):
        return {"case_id": case_id, "verdict": "error", "reason": "case_id or slot missing"}
    if case_digest(stored_case(record)) != case_id:
        return {"case_id": case_id, "verdict": "error", "reason": "case_id does not match stored case data"}
    try:
        config = validators["config"].from_yaml(str(record.get("recipe")), repo_root=validators["root"])
    except Exception as error:
        return {"case_id": case_id, "verdict": "error", "reason": f"replay_error:{error}"}
    record_seed = record.get("seed")
    if record_seed != config.seed:
        return {
            "case_id": case_id,
            "verdict": "error",
            "reason": f"seed drift: artifact seed {record_seed!r} does not match recipe seed {config.seed!r}",
        }
    if not config.synthetic_only:
        return {
            "case_id": case_id,
            "verdict": "error",
            "reason": f"recipe is not synthetic_only; this audit does not read real homes: {record.get('recipe')}",
        }
    validated, slot_error = validate_slot({"slot": slot}, validators)
    if slot_error or validated is None:
        return {
            "case_id": case_id,
            "verdict": "error",
            "reason": f"invalid slot: {slot_error or 'unparseable'}",
        }
    try:
        row, rejection = generate_slot_row(validated, config, validators)
        defects: list[str] = []
        row_defect = None
        if row is not None:
            defects, row_defect = evaluate_generated_row(row, config, validators)
    except Exception as error:
        return {"case_id": case_id, "verdict": "error", "reason": f"replay_error:{error}"}
    result: dict[str, Any] = {
        "case_id": case_id,
        "slot": slot,
        "rejection": rejection,
        "defects": defects,
        "row_defect": row_defect,
    }
    if row is None:
        result["verdict"] = "resolved"
        result["reason"] = f"generator_rejected:{rejection}"
    elif defects:
        result["verdict"] = "persistent"
        result["reason"] = ";".join(defects)
    else:
        result["verdict"] = "resolved"
        result["reason"] = "no defects"
    return result


def run_replay(args: argparse.Namespace) -> int:
    try:
        validators = load_validators()
        records = load_records(args.cases)
    except Exception as error:
        print(f"cannot load replay input: {error}", file=sys.stderr)
        return 2
    recipe_inputs = sorted(
        {str(record["recipe"]) for record in records if isinstance(record, dict) and record.get("recipe")}
    )
    guard = guard_paths({"out": args.out, "clusters": args.clusters}, [args.cases] + recipe_inputs)
    if guard:
        print(guard, file=sys.stderr)
        return 2
    results = [replay_record(record, validators) for record in records]
    if args.out:
        write_records(args.out, results)
    if args.clusters:
        write_json(args.clusters, {"replay": cluster_records(results)})
    counts = {"persistent": 0, "resolved": 0, "error": 0}
    for result in results:
        counts[str(result["verdict"])] = counts.get(str(result["verdict"]), 0) + 1
    print(
        f"replayed: {len(results)}  persistent: {counts['persistent']}  "
        f"resolved: {counts['resolved']}  error: {counts['error']}"
    )
    for result in results:
        print(f"  {result['case_id']}: {result['verdict']} ({result['reason']})")
    if counts["persistent"] or counts["error"]:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Send rendered prompts of sampled corpus rows to a teacher model and report "
        "agreement with the gold labels."
    )
    parser.add_argument("corpus", nargs="?", default=None, help="training corpus JSONL file (audit mode)")
    parser.add_argument("--endpoint", default=None, help="base URL of the chat completions server")
    parser.add_argument("--model", default=None, help="model name for the teacher")
    parser.add_argument("--api-key-env", default=None, help="environment variable holding the API key")
    parser.add_argument("--sample", type=int, default=200, help="number of rows to sample")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument("--out", default=None, help="output JSONL path")
    parser.add_argument("--min-agreement", type=float, default=None, help="fail if agree_target rate is below this")
    parser.add_argument("--max-tokens", type=int, default=None, help="cap teacher completion tokens")
    parser.add_argument("--timeout", type=float, default=600.0, help="per-request timeout in seconds")
    parser.add_argument(
        "--mode",
        choices=("audit", "discover", "replay"),
        default="audit",
        help="audit sends corpus rows to a teacher model; discover proposes generator counterexamples; replay re-runs saved confirmed cases",
    )
    parser.add_argument(
        "--profile",
        choices=("auto", "default", "claude"),
        default="auto",
        help="auto detects Anthropic endpoints and omits sampling fields; default keeps temperature 0; claude forces Anthropic-compatible settings",
    )
    parser.add_argument(
        "--rules",
        action="append",
        default=None,
        help="discover-only rules source path; defaults to fixed repo generator/validation sources",
    )
    parser.add_argument("--budget", type=int, default=8, help="discover-only candidate budget (1-32)")
    parser.add_argument("--recipe", default=DEFAULT_RECIPE, help="discover/replay generator recipe path")
    parser.add_argument("--proposals", default=None, help="discover output JSONL of every candidate with its verdict")
    parser.add_argument("--confirmed", default=None, help="discover output JSONL of confirmed reproducible cases")
    parser.add_argument("--suspected", default=None, help="discover output JSONL of unconfirmed suspected inputs")
    parser.add_argument(
        "--clusters", default=None, help="discover/replay output JSON grouping case ids by local failure reason"
    )
    parser.add_argument("--cases", default=None, help="replay input JSONL of confirmed cases")
    args = parser.parse_args(argv)
    args.send_sampling = {"auto": None, "default": True, "claude": False}[args.profile]
    if args.mode == "audit":
        missing = [
            name
            for name, value in (
                ("corpus", args.corpus),
                ("--endpoint", args.endpoint),
                ("--model", args.model),
                ("--api-key-env", args.api_key_env),
                ("--sample", args.sample),
                ("--out", args.out),
            )
            if value is None
        ]
        if missing:
            parser.error("audit mode requires: " + ", ".join(missing))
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
            send_sampling=args.send_sampling,
        )
    if not 1 <= args.budget <= 32:
        parser.error("--budget must be between 1 and 32")
    if args.mode == "discover":
        if not args.endpoint or not args.model:
            parser.error("discover mode requires --endpoint and --model")
        return run_discover(args)
    if not args.cases or not args.out:
        parser.error("replay mode requires --cases and --out")
    return run_replay(args)


if __name__ == "__main__":
    sys.exit(main())