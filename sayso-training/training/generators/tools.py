
from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from adapters.schema import v2_openai_tools
from generators.context import _REPO_ROOT
from sayso_contract import tool_schema
from generators.capability_registry import CAPABILITIES

HA_TOOL_NAMESPACES: dict[str, str] = {
    "GetDateTime": "llm",
    "GetLiveContext": "homeassistant",
    "HassCancelAllTimers": "intent",
    "HassCancelTimer": "intent",
    "HassClimateSetTemperature": "climate",
    "HassDecreaseTimer": "intent",
    "HassFanSetSpeed": "fan",
    "HassIncreaseTimer": "intent",
    "HassLightSet": "light",
    "HassMediaNext": "media_player",
    "HassMediaPause": "media_player",
    "HassMediaPlayerMute": "media_player",
    "HassMediaPlayerUnmute": "media_player",
    "HassMediaPrevious": "media_player",
    "HassMediaSearchAndPlay": "media_player",
    "HassMediaUnpause": "media_player",
    "HassPauseTimer": "intent",
    "HassSetVolume": "media_player",
    "HassSetVolumeRelative": "media_player",
    "HassSetPosition": "intent",
    "HassStartTimer": "intent",
    "HassTimerStatus": "intent",
    "HassTurnOff": "intent",
    "HassTurnOn": "intent",
    "HassUnpauseTimer": "intent",
    "HassVacuumCleanArea": "vacuum",
    "HassVacuumReturnToBase": "vacuum",
    "HassVacuumStart": "vacuum",
}


def namespaced_tool_name(name: str) -> str:
    namespace = HA_TOOL_NAMESPACES.get(name)
    return f"{namespace}__{name}" if namespace else name


_ALWAYS_OFFERED_NAMESPACES = frozenset({"llm", "homeassistant", "intent"})


def compile_catalog(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return list(
        tool_schema.compile_source_tools(
            [
                {
                    "name": namespaced_tool_name(tool["function"]["name"]),
                    "description": tool["function"].get("description") or "",
                    "parameters": tool["function"]["parameters"],
                }
                for tool in tools
            ]
        ).tools
    )


_DOMAIN_GATED_TOOLS: dict[str, frozenset[str]] = {"HassSetPosition": frozenset({"cover", "valve"})}


def _offered(name: str, domains: set[str]) -> bool:
    gate = _DOMAIN_GATED_TOOLS.get(name)
    if gate is not None:
        return bool(gate & domains)
    return HA_TOOL_NAMESPACES[name] in _ALWAYS_OFFERED_NAMESPACES | domains


def production_catalog(
    home: dict[str, Any], *, removed_tools: tuple[str, ...] | list[str] = ()
) -> list[dict[str, Any]]:
    domains = {entity["domain"] for entity in home.get("entities", [])}
    offered = [
        tool
        for tool in v2_openai_tools()
        if _offered(tool["function"]["name"], domains)
    ]
    catalog = compile_catalog([*offered, *script_tools(home)])
    unknown = set(removed_tools) - {tool["function"]["name"] for tool in catalog}
    if unknown:
        raise ValueError(f"cannot remove tools the catalog does not offer: {sorted(unknown)}")
    return [tool for tool in catalog if tool["function"]["name"] not in set(removed_tools)]


def script_tool_name(entity: dict[str, Any]) -> str:
    object_id = entity["entity_id"].split(".", 1)[1]
    return f"_{object_id}" if object_id[:1].isdigit() else object_id


def script_tools(home: dict[str, Any]) -> list[dict[str, Any]]:
    tools = []
    for entity in sorted(home.get("entities", []), key=lambda item: item["name"]):
        if entity["domain"] != "script":
            continue
        aliases = sorted(set(entity.get("aliases") or []))
        description = entity["name"]
        if aliases:
            description = f"{description}. Aliases: {aliases}"
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": script_tool_name(entity),
                    "description": description,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        )
    return tools


LOCK_COVER_DOMAIN = False


def set_lock_cover_domain(enabled: bool) -> None:
    global LOCK_COVER_DOMAIN
    LOCK_COVER_DOMAIN = bool(enabled)


def _domain_args(entity: dict[str, Any]) -> dict[str, Any]:
    domain = entity["domain"]
    if domain in {"light", "fan", "switch", "media_player", "climate", "vacuum", "scene", "script"}:
        return {"domain": [domain]}
    if LOCK_COVER_DOMAIN and domain in {"lock", "cover"}:
        return {"domain": [domain]}
    return {}


def _media_player_args(entity: dict[str, Any]) -> dict[str, Any]:
    return {"name": entity["name"], "domain": ["media_player"]}


def build_turn_on(entity: dict[str, Any]) -> dict[str, Any]:
    args: dict[str, Any] = {"name": entity["name"], **_domain_args(entity)}
    return {"name": "HassTurnOn", "arguments": args}


def build_turn_off(entity: dict[str, Any]) -> dict[str, Any]:
    args: dict[str, Any] = {"name": entity["name"], **_domain_args(entity)}
    return {"name": "HassTurnOff", "arguments": args}


EXTENDED_LIGHT_COLOURS: tuple[str, ...] = (
    "purple", "pink", "orange", "white", "cyan", "magenta",
    "lavender", "teal", "turquoise", "gold", "lime", "crimson", "violet", "indigo",
)


def build_light_set(entity: dict[str, Any], rng: random.Random, operation: str) -> dict[str, Any]:
    args: dict[str, Any] = {"name": entity["name"], "domain": ["light"]}
    if operation == "set_brightness":
        args["brightness"] = rng.randrange(10, 101)
    elif operation == "set_color":
        args["color"] = rng.choice(("red", "blue", "green", "yellow"))
    elif operation == "set_color_temperature":
        args["temperature"] = rng.choice((2700, 3000, 4000, 5000))
    return {"name": "HassLightSet", "arguments": args}


_POSITION_CHOICES: tuple[int, ...] = (10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90)


def build_set_position(entity: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    args: dict[str, Any] = {"name": entity["name"]}
    if LOCK_COVER_DOMAIN and entity["domain"] == "cover":
        args["domain"] = ["cover"]
    args["position"] = rng.choice(_POSITION_CHOICES)
    return {"name": "HassSetPosition", "arguments": args}


def build_fan_speed(entity: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    return {
        "name": "HassFanSetSpeed",
        "arguments": {
            "name": entity["name"],
            "domain": ["fan"],
            "percentage": rng.randrange(10, 101),
        },
    }


def build_climate_set_temperature(entity: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    return {
        "name": "HassClimateSetTemperature",
        "arguments": {
            "name": entity["name"],
            "temperature": rng.randint(65, 75),
        },
    }


def build_media_pause(entity: dict[str, Any]) -> dict[str, Any]:
    return {"name": "HassMediaPause", "arguments": _media_player_args(entity)}


def build_media_unpause(entity: dict[str, Any]) -> dict[str, Any]:
    return {"name": "HassMediaUnpause", "arguments": _media_player_args(entity)}


def build_set_volume(entity: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    args = _media_player_args(entity)
    args["volume_level"] = rng.randrange(10, 81)
    return {"name": "HassSetVolume", "arguments": args}


def build_volume_relative(entity: dict[str, Any], *, direction: str = "up", rng: random.Random | None = None) -> dict[str, Any]:
    if rng is None:
        volume_step: int | str = direction
    else:
        local = random.Random(f"volstep:{rng.getstate()!r}:{entity.get('name', '')}:{direction}")
        if local.random() < 0.4:
            magnitude = local.choice((5, 10, 15, 20, 25, 30))
            volume_step = -magnitude if direction == "down" else magnitude
        else:
            volume_step = direction
    return {
        "name": "HassSetVolumeRelative",
        "arguments": {"name": entity["name"], "volume_step": volume_step},
    }


def build_media_mute(entity: dict[str, Any]) -> dict[str, Any]:
    return {"name": "HassMediaPlayerMute", "arguments": _media_player_args(entity)}


def build_media_unmute(entity: dict[str, Any]) -> dict[str, Any]:
    return {"name": "HassMediaPlayerUnmute", "arguments": _media_player_args(entity)}


def build_media_next(entity: dict[str, Any]) -> dict[str, Any]:
    return {"name": "HassMediaNext", "arguments": _media_player_args(entity)}


def build_media_previous(entity: dict[str, Any]) -> dict[str, Any]:
    return {"name": "HassMediaPrevious", "arguments": _media_player_args(entity)}


MEDIA_SEARCHES: tuple[tuple[str, str], ...] = (
    ("jazz", "music"),
    ("the news", "channel"),
    ("Fleetwood Mac", "artist"),
    ("the morning playlist", "playlist"),
    ("nature documentaries", "tv_show"),
    ("Bluey", "tv_show"),
    ("relaxing piano", "music"),
    ("the football game", "channel"),
)


def build_media_search_and_play(entity: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    query, media_class = rng.choice(MEDIA_SEARCHES)
    return {
        "name": "HassMediaSearchAndPlay",
        "arguments": {"name": entity["name"], "search_query": query, "media_class": media_class},
    }


def build_vacuum_start(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "HassVacuumStart",
        "arguments": {"name": entity["name"], "domain": ["vacuum"]},
    }


def build_vacuum_return_home(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "HassVacuumReturnToBase",
        "arguments": {"name": entity["name"], "domain": ["vacuum"]},
    }


def build_vacuum_clean_area(entity: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "HassVacuumCleanArea",
        "arguments": {"name": entity["name"], "area": entity["area"]},
    }


def build_get_datetime() -> dict[str, Any]:
    return {"name": "GetDateTime", "arguments": {}}


def build_query(entity: dict[str, Any], *, area: str | None = None) -> dict[str, Any]:
    args: dict[str, Any] = {}
    if area:
        args["area"] = area
    elif entity.get("name"):
        args["name"] = entity["name"]
    if entity.get("domain"):
        args["domain"] = entity["domain"]
    return {"name": "GetLiveContext", "arguments": args}


def build_cancel_all_timers(area: str | None = None) -> dict[str, Any]:
    args: dict[str, Any] = {}
    if area:
        args["area"] = area
    return {"name": "HassCancelAllTimers", "arguments": args}


def build_start_timer(rng: random.Random, *, name: str | None = None) -> dict[str, Any]:
    shape = rng.choices(("single", "hours_minutes", "minutes_seconds"), weights=(60, 25, 15))[0]
    if shape == "hours_minutes":
        half = rng.random() < 0.3
        args: dict[str, Any] = {
            "hours": rng.choice((1, 1, 1, 2)) if half else rng.randint(1, 3),
            "minutes": 30 if half else rng.randint(1, 59),
        }
    elif shape == "minutes_seconds":
        half = rng.random() < 0.3
        args = {
            "minutes": 1 if half and rng.random() < 0.5 else rng.randint(1, 59),
            "seconds": 30 if half else rng.randint(5, 55),
        }
    else:
        unit, low, high = rng.choices((("minutes", 1, 90), ("seconds", 10, 90), ("hours", 1, 3)), weights=(6, 2, 2))[0]
        value = 30 if unit == "minutes" and rng.random() < 0.1 else rng.randint(low, high)
        args = {unit: value}
    if name:
        args["name"] = name
    return {"name": "HassStartTimer", "arguments": args}


def _timer_scope_args(name: str | None, area: str | None) -> dict[str, Any]:
    if name:
        return {"name": name}
    if area:
        return {"area": area}
    return {}


def build_pause_timer(*, name: str | None = None, area: str | None = None) -> dict[str, Any]:
    return {"name": "HassPauseTimer", "arguments": _timer_scope_args(name, area)}


def build_timer_status(*, name: str | None = None, area: str | None = None) -> dict[str, Any]:
    return {"name": "HassTimerStatus", "arguments": _timer_scope_args(name, area)}


def build_unpause_timer(*, name: str | None = None, area: str | None = None) -> dict[str, Any]:
    return {"name": "HassUnpauseTimer", "arguments": _timer_scope_args(name, area)}


def build_cancel_timer(*, name: str | None = None, area: str | None = None) -> dict[str, Any]:
    args: dict[str, Any] = {}
    if name:
        args["name"] = name
    if area:
        args["area"] = area
    return {"name": "HassCancelTimer", "arguments": args}


def build_adjust_timer(
    rng: random.Random, *, direction: str, name: str | None = None, area: str | None = None
) -> dict[str, Any]:
    roll = rng.random()
    if roll < 0.25:
        args: dict[str, Any] = {"seconds": rng.choice((10, 15, 30, 45))}
    elif roll < 0.90:
        args = {"minutes": rng.choice((1, 2, 5, 10, 15))}
    else:
        args = {"hours": rng.choice((1, 2))}
    if name:
        args["name"] = name
    if area:
        args["area"] = area
    tool = "HassIncreaseTimer" if direction == "increase" else "HassDecreaseTimer"
    return {"name": tool, "arguments": args}


def build_area_call(
    capability: str,
    operation: str,
    area: str | None,
    *,
    floor: str | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    cap = CAPABILITIES[capability]
    domain = cap.domain
    tool = _operation_tool(operation, capability)
    if tool == "HassVacuumCleanArea":
        if area:
            return {"name": tool, "arguments": {"area": area}}
        return {"name": "HassVacuumStart", "arguments": {"domain": ["vacuum"], "floor": floor}}
    args: dict[str, Any] = {"area": area} if area else {}
    if floor:
        args["floor"] = floor
    if domain in {"light", "fan", "switch", "media_player", "climate", "vacuum", "scene", "script"}:
        args["domain"] = [domain]
    elif domain == "lock":
        args["domain"] = ["lock"]
    elif cap.device_class:
        args["device_class"] = [cap.device_class]
    if tool in {"HassMediaSearchAndPlay", "HassSetVolumeRelative", "HassClimateSetTemperature", "HassSetPosition"}:
        args.pop("domain", None)
        args.pop("device_class", None)
    if tool == "HassSetPosition" and rng:
        args["position"] = rng.choice(_POSITION_CHOICES)
    if tool == "HassLightSet" and rng:
        settings = build_light_set({"name": "", "domain": "light"}, rng, operation)["arguments"]
        args.update({key: value for key, value in settings.items() if key not in {"name", "domain"}})
    if tool == "HassFanSetSpeed" and rng:
        args["percentage"] = rng.randrange(10, 101)
    if tool == "HassClimateSetTemperature" and rng:
        args["temperature"] = rng.randint(65, 75)
    if tool == "HassSetVolume" and rng:
        args["volume_level"] = rng.randrange(20, 80)
    if tool == "HassSetVolumeRelative":
        args["volume_step"] = "down" if operation == "volume_down" else "up"
    if tool == "HassMediaSearchAndPlay" and rng:
        query, media_class = rng.choice(MEDIA_SEARCHES)
        args["search_query"] = query
        args["media_class"] = media_class
    return {"name": tool, "arguments": args}


_OPERATION_TOOLS: dict[str, str] = {
    "turn_on": "HassTurnOn",
    "open": "HassTurnOn",
    "lock": "HassTurnOn",
    "activate": "HassTurnOn",
    "run": "HassTurnOn",
    "turn_off": "HassTurnOff",
    "close": "HassTurnOff",
    "unlock": "HassTurnOff",
    "set_brightness": "HassLightSet",
    "set_color": "HassLightSet",
    "set_color_temperature": "HassLightSet",
    "set_speed": "HassFanSetSpeed",
    "set_temperature": "HassClimateSetTemperature",
    "set_position": "HassSetPosition",
    "play": "HassMediaUnpause",
    "pause": "HassMediaPause",
    "next_track": "HassMediaNext",
    "previous_track": "HassMediaPrevious",
    "volume_set": "HassSetVolume",
    "volume_up": "HassSetVolumeRelative",
    "volume_down": "HassSetVolumeRelative",
    "mute": "HassMediaPlayerMute",
    "unmute": "HassMediaPlayerUnmute",
    "search_and_play": "HassMediaSearchAndPlay",
    "return_home": "HassVacuumReturnToBase",
    "clean_area": "HassVacuumCleanArea",
    "cancel_all": "HassCancelAllTimers",
    "cancel": "HassCancelTimer",
    "unpause": "HassUnpauseTimer",
    "increase": "HassIncreaseTimer",
    "decrease": "HassDecreaseTimer",
    "status": "HassTimerStatus",
    "query_state": "GetLiveContext",
}


def _operation_tool(operation: str, capability: str) -> str:
    if operation == "start":
        return "HassVacuumStart" if capability == "vacuums" else "HassStartTimer"
    if operation == "pause" and capability == "timers":
        return "HassPauseTimer"
    if operation not in _OPERATION_TOOLS:
        raise KeyError(f"no tool mapped for {capability!r} operation {operation!r}")
    return _OPERATION_TOOLS[operation]


_ENTITY_CALLS: dict[str, Callable[[dict[str, Any], random.Random], dict[str, Any]]] = {
    "turn_on": lambda entity, _rng: build_turn_on(entity),
    "open": lambda entity, _rng: build_turn_on(entity),
    "lock": lambda entity, _rng: build_turn_on(entity),
    "activate": lambda entity, _rng: build_turn_on(entity),
    "run": lambda entity, _rng: build_turn_on(entity),
    "turn_off": lambda entity, _rng: build_turn_off(entity),
    "close": lambda entity, _rng: build_turn_off(entity),
    "unlock": lambda entity, _rng: build_turn_off(entity),
    "set_speed": build_fan_speed,
    "set_temperature": build_climate_set_temperature,
    "set_position": build_set_position,
    "play": lambda entity, _rng: build_media_unpause(entity),
    "pause": lambda entity, _rng: build_media_pause(entity),
    "volume_set": build_set_volume,
    "volume_up": lambda entity, rng: build_volume_relative(entity, direction="up", rng=rng),
    "volume_down": lambda entity, rng: build_volume_relative(entity, direction="down", rng=rng),
    "mute": lambda entity, _rng: build_media_mute(entity),
    "unmute": lambda entity, _rng: build_media_unmute(entity),
    "next_track": lambda entity, _rng: build_media_next(entity),
    "previous_track": lambda entity, _rng: build_media_previous(entity),
    "search_and_play": build_media_search_and_play,
    "return_home": lambda entity, _rng: build_vacuum_return_home(entity),
    "clean_area": lambda entity, _rng: build_vacuum_clean_area(entity),
}

def _maybe_area(rng: random.Random, area: str | None, share: float) -> str | None:
    return area if area and rng.random() < share else None


_TIMER_CALLS: dict[str, Callable[[random.Random, str | None], dict[str, Any]]] = {
    "cancel_all": lambda rng, area: build_cancel_all_timers(_maybe_area(rng, area, 0.5)),
    "start": lambda rng, _area: build_start_timer(rng),
    "pause": lambda rng, area: build_pause_timer(area=_maybe_area(rng, area, 0.3)),
    "unpause": lambda rng, area: build_unpause_timer(area=_maybe_area(rng, area, 0.3)),
    "cancel": lambda rng, area: build_cancel_timer(area=_maybe_area(rng, area, 0.35)),
    "status": lambda rng, area: build_timer_status(area=_maybe_area(rng, area, 0.3)),
    "increase": lambda rng, area: build_adjust_timer(rng, direction="increase", area=_maybe_area(rng, area, 0.35)),
    "decrease": lambda rng, area: build_adjust_timer(rng, direction="decrease", area=_maybe_area(rng, area, 0.35)),
}


def build_call_for_operation(
    entity: dict[str, Any] | None,
    capability: str,
    operation: str,
    rng: random.Random,
    *,
    area: str | None = None,
    floor: str | None = None,
) -> dict[str, Any]:
    if capability == "timers" and (timer_call := _TIMER_CALLS.get(operation)):
        return timer_call(rng, area)

    if operation == "query_state":
        if entity is not None:
            return build_query(entity)
        if area:
            domain_entity = {"domain": CAPABILITIES[capability].domain} if rng.random() < 0.6 else {}
            return build_query(domain_entity, area=area)
        return {
            "name": "GetLiveContext",
            "arguments": {"domain": CAPABILITIES[capability].domain},
        }

    if entity is None:
        if area or floor:
            return build_area_call(capability, operation, area, floor=floor, rng=rng)
        raise ValueError("entity or area required for operation")

    if operation == "run" and capability == "scripts":
        return {"name": script_tool_name(entity), "arguments": {}}
    if operation.startswith("set_") and capability == "lights":
        return build_light_set(entity, rng, operation)
    if operation == "start" and capability == "vacuums":
        return build_vacuum_start(entity)

    build = _ENTITY_CALLS.get(operation)
    if build is None:
        raise ValueError(f"unsupported operation {operation!r} for {capability!r}")
    return build(entity, rng)


