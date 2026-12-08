from __future__ import annotations

import json
import re
from typing import Any

PERSONA_EN = (
    "You are 'Al', a helpful AI Assistant that controls the devices in a house. "
    "Complete the following task as instructed with the information provided only."
)
STATIC_CONTEXT_HEADER = "Static Context: An overview of the areas and the devices in this smart home:"
CURRENT_DATE_PINNED = "The current time and date is 12:00 PM on Thursday January 01, 2026"
DEVICES_HEADER = "Devices:"
AREA_HEADER = "Area"
USER_INSTRUCTION = "User instruction:"

DEFAULT_EXTRA_ATTRIBUTES_TO_EXPOSE = [
    "rgb_color",
    "brightness",
    "temperature",
    "humidity",
    "fan_mode",
    "media_title",
    "volume_level",
    "item",
    "wind_speed",
]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")


def build_devices(home: dict[str, Any]) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    entities = sorted(
        home.get("entities") or [],
        key=lambda entity: (entity["domain"], slugify(entity["name"])),
    )
    for entity in entities:
        domain = entity["domain"]
        entity_id = f"{domain}.{slugify(entity['name'])}"
        state = entity.get("state") or "unknown"
        source = entity.get("attributes") or {}
        attributes = [
            str(source[key])
            for key in DEFAULT_EXTRA_ATTRIBUTES_TO_EXPOSE
            if source.get(key) is not None
        ]
        area = entity.get("area")
        devices.append(
            {
                "entity_id": entity_id,
                "name": entity["name"],
                "state": state,
                "attributes": attributes,
                "area_name": area,
                "area_id": slugify(area) if area else None,
            }
        )
        for alias in entity.get("aliases") or []:
            devices.append(
                {
                    "entity_id": entity_id,
                    "name": alias,
                    "state": state,
                    "attributes": attributes,
                    "area_name": area,
                    "area_id": slugify(area) if area else None,
                }
            )
    return devices


def render_system_prompt(home: dict[str, Any]) -> str:
    devices = build_devices(home)
    lines = [PERSONA_EN, DEVICES_HEADER]
    for device in devices:
        if device["area_id"] is not None:
            continue
        tail = ";".join(["", *device["attributes"]])
        lines.append(f"{device['entity_id']} '{device['name']}' = {device['state']}{tail}")
    area_devices = sorted(
        (device for device in devices if device["area_id"] is not None),
        key=lambda device: device["area_name"],
    )
    run_area: str | None = None
    for device in area_devices:
        area = device["area_name"]
        if area != run_area:
            run_area = area
            lines.append(f"## {AREA_HEADER}: {area}")
        tail = ";".join(device["attributes"])
        lines.append(f"{device['entity_id']} '{device['name']}' = {device['state']};{tail}")
    lines.append(CURRENT_DATE_PINNED)
    lines.append(USER_INSTRUCTION)
    return "\n".join(lines)


def plain_name(name: str) -> str:
    return name.rsplit("__", 1)[-1]


NAMESPACED_TOOL_PATTERN = re.compile(r"[a-z_]+__[A-Za-z]+")


def _plain_namespaced(match: "re.Match[str]") -> str:
    return plain_name(match.group(0))


def _strip_namespaced_tool_names(value: Any) -> Any:
    if isinstance(value, str):
        return NAMESPACED_TOOL_PATTERN.sub(_plain_namespaced, value)
    if isinstance(value, dict):
        return {
            _strip_namespaced_tool_names(key): _strip_namespaced_tool_names(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_strip_namespaced_tool_names(item) for item in value]
    return value


def home_llm_tool_content(content: str) -> str:
    try:
        parsed = json.loads(content)
    except ValueError:
        return NAMESPACED_TOOL_PATTERN.sub(_plain_namespaced, content)
    return json.dumps(_strip_namespaced_tool_names(parsed), ensure_ascii=False)


def home_llm_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for tool in sorted(tools, key=lambda item: plain_name(item["function"]["name"])):
        function = tool["function"]
        result.append(
            {
                "type": "function",
                "function": {
                    "name": plain_name(function["name"]),
                    "description": function.get("description") or "",
                    "parameters": function["parameters"],
                    "strict": True,
                },
            }
        )
    return result


def home_llm_messages(home: dict[str, Any], utterance: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": render_system_prompt(home)},
        {"role": "user", "content": utterance},
    ]


def home_from_static_context(content: str) -> dict[str, Any]:
    import yaml

    lines = content.splitlines()
    if STATIC_CONTEXT_HEADER not in lines:
        return {"entities": []}
    block: list[str] = []
    for line in lines[lines.index(STATIC_CONTEXT_HEADER) + 1 :]:
        if line.startswith("- ") or line.startswith("  "):
            block.append(line)
        else:
            break
    entities: list[dict[str, Any]] = []
    for entry in yaml.safe_load("\n".join(block)) or []:
        names = [part.strip() for part in entry["names"].split(",")]
        area = entry.get("areas")
        entities.append(
            {
                "name": names[0],
                "aliases": names[1:],
                "domain": entry["domain"],
                "area": area if area and area != "Unassigned" else None,
            }
        )
    return {"entities": entities}


def homellm_training_row(row: dict[str, Any]) -> dict[str, Any]:
    messages = row.get("messages") or []
    content = (messages[0].get("content") or "") if messages else ""
    converted = [{**messages[0], "content": render_system_prompt(home_from_static_context(content))}]
    for message in messages[1:]:
        message = dict(message)
        calls = message.get("tool_calls")
        if calls:
            message["tool_calls"] = [
                {**call, "function": {**call["function"], "name": plain_name(call["function"]["name"])}}
                for call in calls
            ]
        if message.get("role") == "tool" and isinstance(message.get("content"), str):
            message["content"] = home_llm_tool_content(message["content"])
        converted.append(message)
    return {**row, "messages": converted, "tools": home_llm_tools(row.get("tools") or [])}