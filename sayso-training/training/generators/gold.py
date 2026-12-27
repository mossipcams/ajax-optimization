
from __future__ import annotations

import re
import zlib

import random
from typing import Any

from generators.capability_registry import (
    CAPABILITIES,
    SupportLevel,
    entities_supporting,
    entity_supports,
    trainable_operations,
)
from generators.homes import entities_in_area, entities_of_capability
from generators.coverage import bare_tool_name
from generators.tools import build_call_for_operation, build_get_datetime

CLEAN_AREA_ELSEWHERE_RATE = 0.0


def set_clean_area_elsewhere_rate(rate: float) -> None:
    global CLEAN_AREA_ELSEWHERE_RATE
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"clean_area_elsewhere_rate must be within [0, 1], got {rate}")
    CLEAN_AREA_ELSEWHERE_RATE = rate


def _home_area_names(home: dict[str, Any]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for area in home.get("areas") or []:
        if not area or area == "Unassigned":
            continue
        fold = area.casefold()
        if fold in seen:
            continue
        seen.add(fold)
        ordered.append(area)
    for entity in home.get("entities") or []:
        area = entity.get("area")
        if not area or area == "Unassigned":
            continue
        fold = area.casefold()
        if fold in seen:
            continue
        seen.add(fold)
        ordered.append(area)
    return ordered


def _vacuum_clean_referent(entity: dict[str, Any], rng: random.Random) -> str:
    area_fold = entity["area"].casefold()
    aliases = [
        alias
        for alias in names_of(entity)
        if alias != entity["name"] and area_fold not in alias.casefold()
    ]
    if aliases:
        return rng.choice(aliases)
    for alias in names_of(entity):
        if area_fold not in alias.casefold():
            return alias
    return entity["name"]


def _apply_vacuum_clean_elsewhere(
    scenario: dict[str, Any],
    entity: dict[str, Any],
    expected: dict[str, Any],
    rng: random.Random,
) -> dict[str, Any]:
    if (
        CLEAN_AREA_ELSEWHERE_RATE <= 0
        or scenario.get("capability") != "vacuums"
        or scenario.get("operation") != "clean_area"
        or expected.get("kind") != "action"
    ):
        return expected
    calls = expected.get("calls") or []
    if len(calls) != 1 or calls[0].get("name") != "HassVacuumCleanArea":
        return expected
    if rng.random() >= CLEAN_AREA_ELSEWHERE_RATE:
        return expected
    home = scenario["home"]
    candidates = [
        area
        for area in _home_area_names(home)
        if area.casefold() != entity["area"].casefold()
    ]
    if not candidates:
        return expected
    cleaned = rng.choice(candidates)
    calls[0]["arguments"]["area"] = cleaned
    scenario["vacuum_clean_elsewhere"] = True
    referent = _vacuum_clean_referent(entity, rng)
    scenario["spoken_targets"] = {**scenario.get("spoken_targets", {}), entity["name"]: referent}
    satellite = home.get("sayso_entity_area")
    if satellite and cleaned == satellite and rng.random() < 0.4:
        scenario["vacuum_clean_satellite_phrase"] = True
    return expected


def expected_action(
    entity: dict[str, Any],
    operation: str,
    rng: random.Random,
    *,
    area: str | None = None,
    floor: str | None = None,
) -> dict[str, Any]:
    capability = entity.get("capability", "")
    call = build_call_for_operation(entity, capability, operation, rng, area=area, floor=floor)
    payload: dict[str, Any] = {"kind": "action", "calls": [call]}
    if capability == "scripts":
        payload["script_targets"] = [entity["name"]]
    return payload


def expected_datetime() -> dict[str, Any]:
    return {"kind": "action", "calls": [build_get_datetime()]}


def expected_status(entity: dict[str, Any]) -> dict[str, Any]:
    from generators.tools import build_query

    return {
        "kind": "status",
        "calls": [build_query(entity)],
        "state": entity["state"],
    }


def expected_no_action(response: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"kind": "no_action", "response": response, "calls": []}
    payload.update(extra)
    return payload


def expected_unexposed_domain(
    home: dict[str, Any], rng: random.Random
) -> dict[str, Any] | None:
    targets = [
        entity
        for entity in home.get("context_entities") or []
        if entity["domain"] in {"person", "sun"}
    ]
    if not targets:
        return None
    target = rng.choice(targets)
    return expected_no_action(
        "refuse",
        subfamily="unexposed_domain",
        unavailable={"domain": target["domain"], "name": target["name"]},
    )


def gold_matches_family(expected: dict[str, Any], family: str) -> bool:
    kind = expected.get("kind")
    response = expected.get("response")
    if family == "follow_up":
        if kind == "no_action" and response == "clarify":
            return True
        return kind == "action"
    if family == "correction":
        return kind == "action" and bool(expected.get("calls"))
    if family == "clarify":
        return kind == "no_action" and response == "clarify"
    if family == "junk":
        return kind == "no_action" and response in ("clarify", "not_understood")
    if family == "absence":
        return kind == "no_action" and response in ("area_unavailable", "device_absent", "refuse", "device_not_exposed")
    if family == "unavailable":
        return (
            kind == "no_action"
            and response == "unsupported"
            and bool(expected.get("unavailable_tools"))
        )
    if family == "unsupported":
        return (
            kind == "no_action"
            and response in ("device_unsupported", "unsupported")
            and not expected.get("unavailable_tools")
        )
    if family == "datetime":
        calls = expected.get("calls") or []
        return kind == "action" and any(
            bare_tool_name(call.get("name")) == "GetDateTime" for call in calls
        )
    if family == "status":
        return kind == "status"
    if family == "settings":
        return kind == "action"
    if family in {"ordinary", "aliases"}:
        return kind == "action"
    if family in {"multi_action", "exclusion"}:
        return kind == "action" and len(expected.get("calls") or []) >= 2
    return True


def gold_from_scenario(scenario: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    if scenario.get("family") == "datetime" or scenario.get("capability") == "datetime":
        return expected_datetime()
    home = scenario["home"]
    capability = scenario["capability"]
    operation = scenario["operation"]
    targeting = scenario.get("targeting", "individual")
    cap_spec = CAPABILITIES[capability]
    op_spec = next((op for op in cap_spec.operations if op.name == operation), None)

    if scenario.get("robustness") == "unavailable":
        if op_spec and op_spec.support == SupportLevel.UNAVAILABLE:
            return expected_no_action(
                "unsupported",
                blocker=op_spec.blocker if op_spec else cap_spec.blocker,
            )
        if op_spec and op_spec.tool_name:
            requested = gold_from_scenario(
                {**scenario, "robustness": "ordinary", "targeting": "individual"}, rng
            )
            withheld = [op_spec.tool_name]
            scenario["removed_tools"] = withheld
            return expected_no_action(
                "unsupported",
                requested=requested,
                unavailable_tools=withheld,
            )

    if scenario.get("robustness") == "unsupported" and op_spec and op_spec.support != SupportLevel.UNAVAILABLE:
        requested = gold_from_scenario(
            {**scenario, "robustness": "ordinary", "targeting": "individual"}, rng
        )
        return expected_no_action(
            "unsupported", requested=requested,
            unavailable_tools=list(dict.fromkeys(call["name"] for call in requested.get("calls", []))),
        )

    if op_spec and op_spec.support == SupportLevel.UNAVAILABLE:
        return expected_no_action(
            "unsupported",
            blocker=op_spec.blocker if op_spec else cap_spec.blocker,
        )

    if capability == "timers" and op_spec is not None and op_spec.support is SupportLevel.SUPPORTED:
        area = scenario.get("area")
        call = build_call_for_operation(None, capability, operation, rng, area=area)
        if operation != "cancel_all":
            _name_timer(call, scenario, rng)
        return {"kind": "action", "calls": [call]}

    if scenario.get("type_only_ask"):
        candidates = scenario.get("type_only_candidates") or []
        if len(candidates) >= 2:
            return expected_no_action("clarify", candidates=list(candidates[:2]))
        return expected_no_action("clarify")

    if scenario.get("robustness") == "ambiguity":
        return _ambiguous_gold(home, capability, operation, rng, scenario.get("request_intent"))

    if operation == "query_state":
        entity = _pick_entity(scenario, rng)
        if targeting == "area":
            area_status = _expected_area_status(scenario)
            if area_status is not None:
                return area_status
        if entity is None:
            return expected_no_action("clarify")
        return expected_status(entity)

    if targeting == "area":
        area = scenario.get("area") or home["sayso_entity_area"]
        present = entities_in_area(home, capability, area)
        matches = entities_supporting(present, capability, operation)
        if not matches:
            if present:
                return {"kind": "reject", "reason": "entity_lacks_capability", "calls": []}
            return expected_no_action(
                "area_unavailable",
                unavailable={"area": area.casefold(), "type": _type_label(capability)},
            )
        if len(matches) == 1:
            expected = expected_action(matches[0], operation, rng)
            return _apply_vacuum_clean_elsewhere(scenario, matches[0], expected, rng)
        call = build_call_for_operation(None, capability, operation, rng, area=area)
        return {"kind": "action", "calls": [call]}

    if targeting == "floor":
        floor = scenario.get("floor") or "Upstairs"
        on_floor = [e for e in entities_of_capability(home, capability) if e["floor"] == floor]
        matches = entities_supporting(on_floor, capability, operation)
        if not matches:
            return expected_no_action("clarify")
        call = build_call_for_operation(None, capability, operation, rng, floor=floor)
        return {"kind": "action", "calls": [call]}

    if targeting == "multiple":
        targets = scenario.get("target_entities") or entities_supporting(
            entities_of_capability(home, capability), capability, operation
        )[:2]
        if not targets:
            return expected_no_action("clarify")
        calls, script_targets = [], []
        for entity in targets:
            entity_cap = entity["capability"]
            chosen_op = operation
            if entity_cap != capability or not entity_supports(entity, entity_cap, operation):
                usable = [
                    op for op in trainable_operations(CAPABILITIES[entity_cap])
                    if entity_supports(entity, entity_cap, op.name)
                ]
                if not usable:
                    return expected_no_action("clarify")
                chosen_op = rng.choice(usable).name
            action = expected_action(entity, chosen_op, rng)
            calls.extend(action["calls"])
            script_targets.extend(action.get("script_targets", []))
        if scenario.get("timer_companion"):
            timer = build_call_for_operation(None, "timers", "start", rng)
            _name_timer(timer, scenario, rng)
            calls.append(timer)
        return {"kind": "action", "calls": calls, "script_targets": script_targets}

    target = scenario.get("target_entity")
    if target and not entity_supports(target, capability, operation):
        return {"kind": "reject", "reason": "entity_lacks_capability", "calls": []}
    entity = _pick_entity(scenario, rng)
    if entity is None:
        return expected_no_action("clarify")
    expected = expected_action(entity, operation, rng)
    return _apply_vacuum_clean_elsewhere(scenario, entity, expected, rng)


def _expected_area_status(scenario: dict[str, Any]) -> dict[str, Any] | None:
    home = scenario["home"]
    capability = scenario["capability"]
    area = scenario.get("area") or home["sayso_entity_area"]
    if not entities_in_area(home, capability, area):
        return None
    area_rng = random.Random(zlib.crc32(
        f"area-status:{scenario.get('scenario_index')}:{scenario.get('seed')}".encode()))
    call = build_call_for_operation(None, capability, "query_state", area_rng, area=area)
    from generators.utterances import _AREA_STATUS_WORDS
    arguments = call.get("arguments") or {}
    if arguments.get("domain") not in _AREA_STATUS_WORDS:
        arguments.pop("domain", None)
    domain = arguments.get("domain")
    covered = [
        entity for entity in home["entities"]
        if entity["area"] == area and (domain is None or entity["domain"] == domain)
    ]
    if not covered:
        return None
    return {
        "kind": "status",
        "calls": [call],
        "state": covered[0]["state"],
        "area_states": [(entity["name"], entity["state"]) for entity in covered],
    }


def _name_timer(call: dict[str, Any], scenario: dict[str, Any], rng: random.Random) -> None:
    name = rng.choice((
        "tea", "rice", "pasta", "bread", "coffee", "workout",
        "homework", "stretching", "watering", "roast", "cookies", "meditation",
    ))
    naming_rng = random.Random(zlib.crc32(
        f"timer-naming:{scenario.get('scenario_index')}:{scenario.get('seed')}".encode()))
    if naming_rng.random() >= 0.4:
        call["arguments"]["name"] = name


def _pick_entity(scenario: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    capability = scenario["capability"]
    operation = scenario["operation"]
    target = scenario.get("target_entity")
    if target and entity_supports(target, capability, operation):
        return target
    home = scenario["home"]
    matches = entities_supporting(entities_of_capability(home, capability), capability, operation)
    if not matches:
        return None
    return matches[scenario.get("target_index", 0) % len(matches)]


def names_of(entity: dict[str, Any]) -> list[str]:
    return [entity["name"], *(entity.get("aliases") or [])]


def refers_to(entity: dict[str, Any], noun: str | None) -> bool:
    if not noun:
        return True
    pattern = re.compile(rf"\b{re.escape(noun.casefold())}\b")
    return any(pattern.search(name.casefold()) for name in names_of(entity))


def _requested(
    home: dict[str, Any], capability: str, intent: dict[str, Any] | None
) -> tuple[str, list[dict[str, Any]]]:
    intent = intent or {}
    area = intent.get("area") or home["sayso_entity_area"]
    present = entities_in_area(home, capability, area)
    nouns = ("tv", "television") if capability == "media_players" and intent.get("name") == "tv" else (intent.get("name"),)
    return area, [item for item in present if any(refers_to(item, noun) for noun in nouns)]


def _ambiguous_gold(
    home: dict[str, Any],
    capability: str,
    operation: str,
    rng: random.Random,
    intent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if capability == "scripts":
        return expected_no_action("clarify")
    area, present = _requested(home, capability, intent)
    two_visible_tvs = (
        capability == "media_players" and (intent or {}).get("name") == "tv" and len(present) > 1
    )
    matches = present if two_visible_tvs else entities_supporting(present, capability, operation)
    matches = list({entity["name"].casefold(): entity for entity in matches}.values())
    if len(matches) == 0:
        if present:
            return {"kind": "reject", "reason": "entity_lacks_capability", "calls": []}
        noun = (intent or {}).get("name")
        if noun:
            return expected_no_action(
                "device_absent",
                unavailable={"area": area.casefold(), "type": noun},
            )
        return expected_no_action(
            "area_unavailable",
            unavailable={"area": area.casefold(), "type": _type_label(capability)},
        )
    if len(matches) == 1:
        return expected_status(matches[0]) if operation == "query_state" else expected_action(matches[0], operation, rng)
    return expected_no_action(
        "clarify",
        candidates=[entity["name"] for entity in matches[:3]],
    )


def _type_label(capability: str) -> str:
    labels = {
        "lights": "lights",
        "fans": "fans",
        "switches": "outlets",
        "covers": "blinds",
        "locks": "doors",
        "media_players": "media players",
        "climate": "thermostats",
        "scripts": "scripts",
        "scenes": "scenes",
        "vacuums": "vacuums",
        "timers": "timers",
        "buttons": "buttons",
        "todo_lists": "shopping lists",
        "lawn_mowers": "lawn mowers",
    }
    return labels.get(capability, "devices")


def target_names_from_expected(expected: dict[str, Any]) -> list[str]:
    names: list[str] = []
    scripts = iter(expected.get("script_targets") or [])
    for call in expected.get("calls") or []:
        args = call.get("arguments") or {}
        if isinstance(args.get("name"), str):
            names.append(args["name"])
        elif not call["name"].startswith(("Hass", "Get")):
            names.append(next(scripts))
    return names
