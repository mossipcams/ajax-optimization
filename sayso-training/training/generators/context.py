
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)
from training_paths import configure

configure()

from sayso_contract import area_context as _area_context
from sayso_contract import compact_prompt

AreaContext = _area_context.AreaContext
build_area_context = _area_context.build_area_context
render_system_prompt = _area_context.render_system_prompt

SAYSO_SYSTEM_PROMPT = """You are SaySo, a local Home Assistant voice agent.
Use the available tools for home state queries and actions. Only claim an action succeeded when its tool result confirms success. Use names, areas, and context supplied by Home Assistant. If a request is ambiguous, ask one short question. Keep spoken responses brief. Do not describe tool calls."""

DYNAMIC_CONTEXT_PROMPT = (
    "You ARE equipped to answer questions about the current state of\n"
    "the home by retrieving live context. This is a primary function. Do not state you lack the\n"
    "functionality if the question requires live data.\n"
    'If the user asks about device existence/type (e.g., "Do I have lights in the bedroom?"): Answer\n'
    "from the static context below.\n"
    'If the user asks about the CURRENT state, value, or mode (e.g., "Is the lock locked?",\n'
    '"Is the fan on?", "What mode is the thermostat in?", "What is the temperature outside?"):\n'
    "    1.  Recognize this requires live data.\n"
    "    2.  You MUST use the provided tool to retrieve live context. This tool will provide the needed real-time information (like temperature from the local weather, lock status, etc.).\n"
    "    3.  Use the tool's response** to answer the user accurately (e.g., \"The temperature outside is [value from tool].\").\n"
    "For general knowledge questions not about the home: Answer truthfully from internal knowledge.\n"
)

STATIC_CONTEXT_HEADER = "Static Context: An overview of the areas and the devices in this smart home:"

NO_ENTITIES_PROMPT = (
    "Only if the user wants to control a device, tell them to expose entities "
    "to their voice assistant in Home Assistant."
)

DEVICE_CONTROL_TOOL_USAGE_PROMPT = (
    "When controlling Home Assistant always call the intent tools. "
    "Use HassTurnOn to lock and HassTurnOff to unlock a lock. "
    "When controlling a device, prefer passing just name and domain. "
    "When controlling an area, prefer passing just area name and domain."
)

OVERVIEW_EXCLUDED_DOMAINS = frozenset({"calendar", "script"})

PROMPT_FORMATS = ("sayso", "compact")
COMPACT_CONTRACT = "compact_v2"
PRODUCTION_CONTRACT = "production_v3"
_prompt_format = "sayso"


def _dump(data: list[dict[str, Any]]) -> str:
    return yaml.dump(
        data,
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=False,
    ).replace(": null\n", ":\n")


def exposed_entities(home: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[tuple[str, dict[str, Any]]] = []
    for entity in home.get("entities", []):
        if entity["domain"] in OVERVIEW_EXCLUDED_DOMAINS:
            continue
        names = dict.fromkeys([entity["name"], *entity.get("aliases", [])])
        info: dict[str, Any] = {"names": ", ".join(names), "domain": entity["domain"]}
        if entity.get("area") and entity["area"] != "Unassigned":
            info["areas"] = entity["area"]
        items.append((entity["name"], info))
    for context_entity in home.get("context_entities") or []:
        domain = context_entity["domain"]
        if domain in OVERVIEW_EXCLUDED_DOMAINS:
            continue
        info = {"names": context_entity["name"], "domain": domain}
        if context_entity.get("area") and context_entity["area"] != "Unassigned":
            info["areas"] = context_entity["area"]
        items.append((context_entity["name"], info))
    return [info for _, info in sorted(items, key=lambda pair: pair[0])]


def _namespaced(text: str) -> str:
    from generators.tools import namespaced_tool_name

    for bare in ("GetLiveContext", "HassTurnOn", "HassTurnOff"):
        text = text.replace(bare, namespaced_tool_name(bare))
    return text


def home_areas(home: dict[str, Any]) -> dict[str, list[str]]:
    areas: dict[str, list[str]] = {
        area: []
        for area in [*(home.get("areas") or []), *(e.get("area") for e in home.get("entities", []))]
        if area and area != "Unassigned"
    }
    for area, aliases in (home.get("area_aliases") or {}).items():
        areas[area] = list(aliases)
    return areas


def area_context_for(home: dict[str, Any], utterance: str) -> AreaContext:
    return build_area_context(utterance, home_areas(home), home.get("sayso_entity_area"))


def serialize_context(home: dict[str, Any], utterance: str = "") -> str:
    entities = exposed_entities(home)
    if entities:
        api_prompt = "\n".join(
            [_namespaced(DYNAMIC_CONTEXT_PROMPT), STATIC_CONTEXT_HEADER, _dump(entities)]
        )
    else:
        api_prompt = NO_ENTITIES_PROMPT
    api_prompt = "\n".join([api_prompt, _namespaced(DEVICE_CONTROL_TOOL_USAGE_PROMPT)])
    return render_system_prompt(
        "\n".join([SAYSO_SYSTEM_PROMPT, api_prompt]), area_context_for(home, utterance)
    )


def system_prompt(home: dict[str, Any], utterance: str = "") -> str:
    if _prompt_format == "compact":
        return compact_system_prompt(home, utterance)
    return serialize_context(home, utterance)


def set_prompt_format(value: str) -> None:
    global _prompt_format
    if value not in PROMPT_FORMATS:
        raise ValueError(f"prompt_format must be one of {PROMPT_FORMATS}, got {value!r}")
    _prompt_format = value


def prompt_format() -> str:
    return _prompt_format


def prompt_contract() -> str:
    return COMPACT_CONTRACT if _prompt_format == "compact" else PRODUCTION_CONTRACT


def compact_home(home: dict[str, Any]) -> dict[str, Any]:
    entities: list[dict[str, Any]] = []
    for source in home.get("entities", []):
        if source["domain"] in OVERVIEW_EXCLUDED_DOMAINS:
            continue
        area = source.get("area")
        names = list(dict.fromkeys([source["name"], *(source.get("aliases") or [])]))
        entities.append(
            {
                "name": source["name"],
                "domain": source["domain"],
                "area": area if area and area != "Unassigned" else None,
                "aliases": names[1:],
            }
        )
    for source in home.get("context_entities") or []:
        if source["domain"] in OVERVIEW_EXCLUDED_DOMAINS:
            continue
        area = source.get("area")
        entities.append(
            {
                "name": source["name"],
                "domain": source["domain"],
                "area": area if area and area != "Unassigned" else None,
                "aliases": [],
            }
        )
    return {"entities": entities}


def compact_system_prompt(home: dict[str, Any], utterance: str = "") -> str:
    return compact_prompt.render_system_prompt(
        compact_home(home),
        compact_prompt.current_date_line(datetime(2026, 1, 1, 12, 0)),
    )


def emit_compact_row(row: dict[str, Any]) -> dict[str, Any]:
    tools = row.get("tools") or []
    messages = []
    for message in row.get("messages") or []:
        message = dict(message)
        calls = message.get("tool_calls")
        if calls:
            message["tool_calls"] = [
                {
                    **call,
                    "function": {
                        **call["function"],
                        "name": compact_prompt.plain_name(call["function"]["name"]),
                    },
                }
                for call in calls
            ]
        if message.get("role") == "tool" and isinstance(message.get("content"), str):
            message["content"] = compact_prompt.strip_tool_namespaces(message["content"], tools)
        messages.append(message)
    return {**row, "messages": messages, "tools": compact_prompt.plain_tool_specs(tools)}
