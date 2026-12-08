#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training_paths import configure

configure()

from evals.cases import Case, load_home, select_cases
from evals.outcomes import PRODUCTION_TEMPERATURE, CaseResult, read_completion
from evals.runner import render_case
from evals.scorer import score, summarize
from homellm_format import (
    home_llm_messages,
    home_llm_tools,
    plain_name,
    render_system_prompt,
    slugify,
)

HOMELLM_REPO = "https://github.com/acon96/home-llm"
HOMELLM_SHA = "83531a95fc4beecec9c38c996a9b033426691802"
HOMELLM_PRESET = "home-functiongemma"

TOOL_CALL_PREFIX = "<start_function_call>"
TOOL_CALL_SUFFIX = "<end_function_call>"

GEMMA_CALL_RE = re.compile(r"call:(?P<name>\w+){(?P<args>.+)}")
GEMMA_ARG_RE = re.compile(r"(?P<key>\w+):<escape>(?P<value>.+?)<escape>")

DEVIATIONS = [
    "Fixture entities carry no live state; home-llm renders HA state.state per device. "
    "Rendered as 'unknown' (SaySo production context also carries no state; status cases "
    "expect GetLiveContext).",
    "home-llm renders the live clock through HA Jinja (as_timestamp(now())); the harness "
    "pins a fixed timestamp for reproducibility.",
    "home-llm builds OAI parameters from HA voluptuous schemas via convert_to_openapi; the "
    "harness uses the eval fixture JSON-schema tool catalog (same tool names/description "
    "shape) and keeps home-llm's 'strict': true wire flag.",
    "entity_id is synthesized HA-style from domain+name because fixtures have no entity_id.",
    "home-llm reads registry aliases per entity; the harness uses fixture aliases and emits "
    "the same one-row-per-alias device listing.",
    "home-llm's Jinja template groups area devices with groupby('area_name'), which "
    "stable-sorts by area_name and emits one '## Area:' header per group; the harness "
    "applies the same sort and grouping over the synthesized entity order.",
    "home-llm sends plain Home Assistant tool names (HassTurnOn, HassBroadcast, "
    "GetLiveContext); the SaySo catalog uses namespaced names (intent__HassTurnOn, "
    "assist_satellite__HassBroadcast). The harness sends the suffix after the last '__' "
    "as home-llm does and maps each parsed call back to the namespaced SaySo name "
    "before scoring; unknown names pass through unchanged.",
    "home-llm's legacy HassCallService fallback schema and service-name rewriting are not "
    "reproduced; the eval catalog never offers HassCallService.",
    "home-llm's JSON-repair fallbacks are reduced to json.loads plus raw_decode from the "
    "first brace; malformed blocks are reported as parse errors instead of repaired.",
    "User content is sent as a plain string, matching home-llm's no-attachment path.",
    "The functiongemma preset prompt has no <tools>/<services> placeholders, so tool "
    "instructions are carried only by the OAI tools parameter, as in home-llm.",
    "home-llm prompts list devices by the entity_id synthesized in build_devices and models "
    "may pass that entity_id as the name argument; Home Assistant accepts an exact entity_id "
    "in the name slot (homeassistant/helpers/intent.py _filter_by_name: "
    "`if candidate.state.entity_id == name`); this harness maps any string name argument "
    "exactly equal to an entity_id synthesized by build_devices for the case's home to that "
    "entity's fixture canonical name before scoring, keeps the raw parsed calls in "
    "parsed_tool_calls, and records the mapped calls as scored_tool_calls. Tool-name "
    "matching stays strict: an unknown tool name remains unknown_tool even when it differs "
    "from an offered plain tool name only by case, and the per-case tool_name_case_only "
    "diagnostic flags that situation without changing outcomes.",
]


def parse_json_block(block: str) -> dict[str, Any] | None:
    try:
        value = json.loads(block)
    except json.JSONDecodeError:
        try:
            value, _ = json.JSONDecoder().raw_decode(block[block.index("{") :])
        except (ValueError, json.JSONDecodeError):
            return None
    if isinstance(value, dict):
        return value
    return None


def parse_gemma_block(block: str) -> dict[str, Any] | None:
    for match in GEMMA_CALL_RE.finditer(block):
        arguments = {}
        for arg_match in GEMMA_ARG_RE.finditer(match.group("args")):
            arguments[arg_match.group("key")] = arg_match.group("value")
        return {"name": match.group("name"), "arguments": arguments}
    return None


def coerce_arguments(name: str, arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        return {}
    arguments = dict(arguments)
    if "brightness" in arguments:
        with contextlib.suppress(TypeError, ValueError):
            brightness = arguments["brightness"]
            if isinstance(brightness, str):
                is_percentage = brightness.strip().endswith("%")
                brightness = float(brightness.strip().rstrip("%"))
                if is_percentage:
                    brightness = brightness / 100.0
            arguments["brightness"] = brightness
            if 0.0 < brightness <= 1.0:
                arguments["brightness"] = int(brightness * 255)
    if "rgb_color" in arguments and isinstance(arguments["rgb_color"], str):
        with contextlib.suppress(ValueError):
            arguments["rgb_color"] = [
                int(part) for part in arguments["rgb_color"][1:-1].split(",")
            ]
    return arguments


def parse_home_llm_output(message: dict[str, Any]) -> dict[str, Any]:
    tool_calls: list[dict[str, Any]] = []
    to_say_parts: list[str] = []
    errors: list[str] = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        name = function.get("name")
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                parsed = parse_gemma_block(arguments)
                if parsed is None:
                    errors.append(f"unparseable tool_call arguments: {arguments!r}")
                    continue
                name = parsed["name"]
                arguments = parsed["arguments"]
        if not isinstance(name, str) or not name:
            errors.append(f"tool_call without name: {call!r}")
            continue
        if isinstance(arguments, str):
            errors.append(f"tool_call arguments not JSON: {arguments!r}")
            continue
        arguments = coerce_arguments(name, arguments)
        if "to_say" in arguments:
            to_say_parts.append(str(arguments.pop("to_say")))
        tool_calls.append({"name": name, "arguments": arguments})
    content = message.get("content") or ""
    if not tool_calls and content:
        blocks = re.findall(
            re.escape(TOOL_CALL_PREFIX) + r"([\s\S]*?)" + re.escape(TOOL_CALL_SUFFIX), content
        )
        for block in blocks:
            parsed = parse_json_block(block) or parse_gemma_block(block)
            if parsed is None:
                errors.append(f"malformed tool-call block: {block!r}")
                continue
            name = parsed.get("name")
            arguments = parsed.get("arguments")
            if not isinstance(name, str) or not name:
                errors.append(f"block without name: {block!r}")
                continue
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError:
                    errors.append(f"block arguments not JSON: {arguments!r}")
                    continue
            arguments = coerce_arguments(name, arguments or {})
            if "to_say" in arguments:
                to_say_parts.append(str(arguments.pop("to_say")))
            tool_calls.append({"name": name, "arguments": arguments})
        if blocks:
            content = re.sub(
                re.escape(TOOL_CALL_PREFIX) + r"[\s\S]*?" + re.escape(TOOL_CALL_SUFFIX),
                "",
                content,
            ).strip()
    if to_say_parts:
        content = " ".join(to_say_parts)
    return {"content": content, "tool_calls": tool_calls, "parse_errors": errors}


def synthesize_raw(parsed: dict[str, Any]) -> dict[str, Any]:
    tool_calls = [
        {
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(call["arguments"]),
            },
        }
        for call in parsed["tool_calls"]
    ]
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": parsed["content"],
                    "tool_calls": tool_calls,
                }
            }
        ]
    }


def entity_id_name_map(home: dict[str, Any]) -> dict[str, str]:
    return {
        f"{entity['domain']}.{slugify(entity['name'])}": entity["name"]
        for entity in home.get("entities") or []
    }


def map_scored_calls(
    parsed: dict[str, Any], name_map: dict[str, str], entity_names: dict[str, str]
) -> list[dict[str, Any]]:
    scored = []
    for call in parsed["tool_calls"]:
        arguments = dict(call["arguments"])
        name = arguments.get("name")
        if isinstance(name, str) and name in entity_names:
            arguments["name"] = entity_names[name]
        scored.append(
            {"name": name_map.get(call["name"], call["name"]), "arguments": arguments}
        )
    return scored


def tool_name_case_only(turn: Any, name_map: dict[str, str]) -> bool:
    unknown = [v["tool_name"] for v in turn.violations if v["code"] == "unknown_tool"]
    if not unknown:
        return False
    offered = {plain.casefold() for plain in name_map}
    return all(name.casefold() in offered for name in unknown)


def evaluate_parsed(
    case: Case, home: dict[str, Any], rendered: dict[str, Any], parsed: dict[str, Any]
) -> tuple[list[dict[str, Any]], CaseResult, bool]:
    name_map = {
        plain_name(tool["function"]["name"]): tool["function"]["name"]
        for tool in rendered["tools"]
    }
    scored_calls = map_scored_calls(parsed, name_map, entity_id_name_map(home))
    turn = read_completion(
        synthesize_raw({**parsed, "tool_calls": scored_calls}),
        rendered["tools"],
        rendered["exposed_domains"],
    )
    result = score(case.id, rendered["expectation"], turn, home=home)
    return scored_calls, result, tool_name_case_only(turn, name_map)


def request_completion(
    base_url: str, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], temperature: float
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "stream": False,
        "temperature": temperature,
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read().decode("utf-8"))


def rescore(args: argparse.Namespace) -> int:
    saved_path = Path(args.rescore).expanduser().resolve()
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    saved_cases = saved.get("cases") or []
    case_results: list[CaseResult] = []
    case_entries: list[dict[str, Any]] = []
    case_only_count = 0
    for index, saved_entry in enumerate(saved_cases, start=1):
        case = select_cases(case_id=saved_entry["case_id"])[0]
        home = load_home(case.household)
        rendered = render_case(case)
        entry: dict[str, Any] = {
            "case_id": case.id,
            "category": case.category,
            "household": case.household,
            "utterance": case.utterance,
        }
        if "transport_error" in saved_entry:
            entry["transport_error"] = saved_entry["transport_error"]
        entry["model_text"] = saved_entry.get("model_text")
        entry["model_tool_calls"] = saved_entry.get("model_tool_calls")
        message = {
            "role": "assistant",
            "content": saved_entry.get("model_text"),
            "tool_calls": saved_entry.get("model_tool_calls"),
        }
        parsed = parse_home_llm_output(message)
        entry["parsed_text"] = parsed["content"]
        entry["parsed_tool_calls"] = parsed["tool_calls"]
        entry["parse_errors"] = parsed["parse_errors"]
        scored_calls, result, case_only = evaluate_parsed(case, home, rendered, parsed)
        case_only_count += int(case_only)
        entry["scored_tool_calls"] = scored_calls
        entry["tool_name_case_only"] = case_only
        entry["outcome"] = result.outcome.value
        entry["passed"] = result.passed
        entry["flags"] = result.flags
        entry["violations"] = result.turn.violations
        entry["expected"] = result.expected
        case_results.append(result)
        case_entries.append(entry)
        print(
            f"[{index}/{len(saved_cases)}] {case.id}: {result.outcome.value} "
            f"passed={result.passed} case_only={case_only}"
        )
    aggregate = summarize(case_results)
    aggregate["tool_name_case_only_cases"] = case_only_count
    output = {
        "home_llm": saved.get(
            "home_llm", {"repo": HOMELLM_REPO, "sha": HOMELLM_SHA, "preset": HOMELLM_PRESET}
        ),
        "model_label": saved.get("model_label"),
        "base_url": saved.get("base_url"),
        "model": saved.get("model"),
        "suite": saved.get("suite"),
        "temperature": saved.get("temperature"),
        "case_count": len(case_results),
        "deviations": DEVIATIONS,
        "rescored_from": str(saved_path),
        "aggregate": aggregate,
        "cases": [
            {**entry, **result.as_dict()} for entry, result in zip(case_entries, case_results)
        ],
    }
    if args.out:
        Path(args.out).write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    print(
        f"passed={aggregate['passed']}/{aggregate['total']} "
        f"rate={aggregate['overall_pass_rate']:.3f} "
        f"tool_name_case_only_cases={case_only_count}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 scripts/homellm_eval.py --model qwen3-30b --dry-run\n"
            "  python3 scripts/homellm_eval.py --model qwen3-30b --out results/qwen3.json\n"
            "  python3 scripts/homellm_eval.py --rescore results/qwen3.json --out results/qwen3-rescored.json\n"
            "  python3 scripts/homellm_eval.py --suite smoke --model qwen3-30b"
        ),
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument("--label", default="unlabeled")
    parser.add_argument("--out", default=None)
    parser.add_argument("--rescore", default=None, help="path to a saved results JSON to rescore")
    parser.add_argument("--suite", default="promotion")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=PRODUCTION_TEMPERATURE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.rescore:
        return rescore(args)

    cases = select_cases(suite=args.suite)
    if args.limit is not None:
        cases = cases[: args.limit]

    if args.dry_run:
        for case in cases:
            home = load_home(case.household)
            rendered = render_case(case)
            print(f"===== {case.id} ({case.category})")
            print(f"----- system ({case.household})")
            print(render_system_prompt(home))
            print("----- user")
            print(case.utterance)
            print("----- tools")
            print(json.dumps(home_llm_tools(rendered["tools"]), indent=1))
        return 0

    if not args.model and not args.dry_run and not args.rescore:
        parser.error("--model is required unless --dry-run or --rescore")

    case_results: list[CaseResult] = []
    case_entries: list[dict[str, Any]] = []
    for case in cases:
        home = load_home(case.household)
        rendered = render_case(case)
        messages = home_llm_messages(home, case.utterance)
        tools = home_llm_tools(rendered["tools"])
        entry: dict[str, Any] = {
            "case_id": case.id,
            "category": case.category,
            "household": case.household,
            "utterance": case.utterance,
        }
        try:
            raw = request_completion(args.base_url, args.model, messages, tools, args.temperature)
            message = raw["choices"][0]["message"]
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as err:
            message = {"role": "assistant", "content": ""}
            entry["transport_error"] = str(err)
        entry["model_text"] = message.get("content")
        entry["model_tool_calls"] = message.get("tool_calls")
        parsed = parse_home_llm_output(message)
        entry["parsed_text"] = parsed["content"]
        entry["parsed_tool_calls"] = parsed["tool_calls"]
        entry["parse_errors"] = parsed["parse_errors"]
        scored_calls, result, case_only = evaluate_parsed(case, home, rendered, parsed)
        entry["scored_tool_calls"] = scored_calls
        entry["tool_name_case_only"] = case_only
        entry["outcome"] = result.outcome.value
        entry["passed"] = result.passed
        entry["flags"] = result.flags
        entry["violations"] = result.turn.violations
        entry["expected"] = result.expected
        case_results.append(result)
        case_entries.append(entry)
        print(f"{case.id}: {result.outcome.value} passed={result.passed}")

    aggregate = summarize(case_results)
    aggregate["tool_name_case_only_cases"] = sum(
        1 for entry in case_entries if entry["tool_name_case_only"]
    )
    output = {
        "home_llm": {"repo": HOMELLM_REPO, "sha": HOMELLM_SHA, "preset": HOMELLM_PRESET},
        "model_label": args.label,
        "base_url": args.base_url,
        "model": args.model,
        "suite": args.suite,
        "temperature": args.temperature,
        "case_count": len(cases),
        "deviations": DEVIATIONS,
        "aggregate": aggregate,
        "cases": [
            {**entry, **result.as_dict()} for entry, result in zip(case_entries, case_results)
        ],
    }
    if args.out:
        Path(args.out).write_text(json.dumps(output, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(json.dumps({k: v for k, v in output.items() if k != "cases"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
