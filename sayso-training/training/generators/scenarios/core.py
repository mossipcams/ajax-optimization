
from __future__ import annotations

import hashlib
import json
import random
import zlib
from collections import Counter
from typing import Any

from generators.capability_registry import (
    CAPABILITIES,
    CapabilitySpec,
    SupportLevel,
    entities_supporting,
    is_satellite,
    is_satellite_name,
    operation_spec,
    required_features,
    trainable_operations,
)
from generators.gold import gold_from_scenario, names_of, target_names_from_expected
from generators.correction import entity_name_contains_area
from generators.tools import namespaced_tool_name
from generators.planning import GENERIC_CONTRAST_RATE
from generators.utterances import _plural, generic_wording_is_unique, names_other_device
from generators.homes import (
    _ENTITY_TEMPLATES,
    _random_entity_name,
    device_areas,
    entities_of_capability,
    generate_home,
    make_entity,
    _reserved_names,
    remove_canonical_alias_collisions,
    suffix_alias,
    suffix_collides,
)


SUFFIX_SPOKEN_RATE = 0.3


def home_areas(home: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    areas = home.get("areas")
    floors = home.get("area_floors")
    if areas and floors:
        return list(areas), dict(floors)
    derived: dict[str, str] = {}
    for entity in home.get("entities", []):
        derived.setdefault(entity["area"], entity.get("floor") or "Main Floor")
    if not derived:
        derived[home.get("sayso_entity_area") or "Living Room"] = "Main Floor"
    return list(derived), derived


def semantic_id(scenario: dict[str, Any]) -> str:
    expected = scenario.get("expected") or {}
    target_ids: list[str] = []
    if scenario.get("target_entity"):
        entity_id = scenario["target_entity"].get("entity_id")
        if entity_id:
            target_ids.append(entity_id)
    for entity in scenario.get("target_entities") or []:
        entity_id = entity.get("entity_id")
        if entity_id:
            target_ids.append(entity_id)
    key = {
        "capability": scenario.get("capability"),
        "operation": scenario.get("operation"),
        "targeting": scenario.get("targeting"),
        "robustness": scenario.get("robustness"),
        "home_id": scenario.get("home", {}).get("home_id"),
        "target_ids": sorted(target_ids),
        "target_names": sorted(target_names_from_expected(expected)),
        "unsupported_names": sorted(expected.get("unsupported_names") or []),
        "unavailable_tools": sorted(expected.get("unavailable_tools") or []),
        "removed_tools": sorted(scenario.get("removed_tools") or []),
        "expected_kind": expected.get("kind"),
        "expected_response": expected.get("response"),
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return f"sem_{digest}"


def _ensure_supporting_in_area(
    home: dict[str, Any],
    capability: str,
    operation: str,
    area: str,
    minimum: int,
    rng: random.Random,
    index: int,
) -> None:
    areas, floors = home_areas(home)
    floor = floors.get(area, "Main Floor")
    owners = tuple(home.get("owners") or ())
    taken = {e["entity_id"].split(".", 1)[1] for e in home["entities"]}
    while True:
        in_area = [
            entity
            for entity in entities_of_capability(home, capability)
            if entity["area"] == area
        ]
        supporting = entities_supporting(in_area, capability, operation)
        if len(supporting) >= minimum:
            return
        name = _random_entity_name(
            capability,
            area,
            len(in_area),
            index,
            rng,
            taken=taken,
            **({"owners": owners} if owners else {}),
        )
        taken.add(_slug(name))
        needed = set(_ENTITY_TEMPLATES[capability][2]) | set(required_features(capability, operation))
        home["entities"].append(
            make_entity(
                name=name,
                capability=capability,
                area=area,
                floor=floor,
                rng=rng,
                features=tuple(sorted(needed)),
            )
        )


def _usable_aliases(entity: dict[str, Any], home: dict[str, Any]) -> list[str]:
    other_names = {
        name.casefold()
        for other in home["entities"]
        if other is not entity
        for name in [other["name"], *other.get("aliases", [])]
    }
    other_full_names = [other["name"].casefold() for other in home["entities"] if other is not entity]
    return [
        alias
        for alias in entity.get("aliases", [])
        if alias.casefold() != entity["name"].casefold()
        and alias.casefold() not in other_names
        and not any(name.endswith(" " + alias.casefold()) for name in other_full_names)
    ]


def _slug(name: str) -> str:
    return "".join(char.casefold() if char.isalnum() else "_" for char in name).strip("_")


def configure_family_scenario(
    home: dict[str, Any],
    capability: str,
    operation: str,
    family: str,
    rng: random.Random,
    index: int,
) -> tuple[str, str, dict[str, Any] | None, list[str]]:
    area = home["sayso_entity_area"]
    removed_tools: list[str] = []
    request_intent: dict[str, Any] | None = None

    if capability == "media_players" and family in {"clarify", "follow_up"}:
        return "area", "ambiguity", {"area": area, "name": "tv"}, removed_tools

    if family in {"clarify", "junk", "follow_up"}:
        _ensure_supporting_in_area(home, capability, operation, area, 2, rng, index)
        return "area", "ambiguity", request_intent, removed_tools

    if family == "correction":
        return "individual", "ordinary", request_intent, removed_tools

    if family == "absence":
        home["entities"] = [
            entity
            for entity in home["entities"]
            if not (entity["capability"] == capability and entity["area"] == area)
        ]
        return "area", "ambiguity", request_intent, removed_tools

    if family == "unavailable":
        op = operation_spec(capability, operation)
        if op and op.support == SupportLevel.UNAVAILABLE:
            return "individual", "unavailable", request_intent, removed_tools
        if op and op.tool_name:
            removed_tools = [op.tool_name]
        withheld = {namespaced_tool_name(tool) for tool in removed_tools}
        for sibling_capability, sibling_tool in (
            ("lights", "light__HassLightSet"),
            ("media_players", "media_player__HassSetVolume"),
        ):
            if sibling_tool in withheld:
                continue
            if any(
                entity["capability"] == sibling_capability for entity in home["entities"]
            ):
                continue
            areas, floors = home_areas(home)
            floor = floors.get(area, "Main Floor")
            owners = tuple(home.get("owners") or ())
            taken = {e["entity_id"].split(".", 1)[1] for e in home["entities"]}
            name = _random_entity_name(
                sibling_capability,
                area,
                0,
                index,
                rng,
                taken=taken,
                **({"owners": owners} if owners else {}),
            )
            home["entities"].append(
                make_entity(
                    name=name,
                    capability=sibling_capability,
                    area=area,
                    floor=floor,
                    rng=rng,
                    features=_ENTITY_TEMPLATES[sibling_capability][2],
                )
            )
        return "individual", "unavailable", request_intent, removed_tools

    if family in {"multi_action", "exclusion"}:
        _ensure_supporting_in_area(home, capability, operation, area, 3 if family == "exclusion" else 2, rng, index)
        return "multiple", family, request_intent, removed_tools

    if family == "unsupported":
        areas, floors = home_areas(home)
        floor = floors.get(area, "Main Floor")
        home["entities"] = [
            entity
            for entity in home["entities"]
            if not (entity["capability"] == capability and entity["area"] == area)
        ]
        _, _, default_features = _ENTITY_TEMPLATES[capability]
        needed = set(required_features(capability, operation))
        incapable_features = tuple(feature for feature in default_features if feature not in needed)
        owners = tuple(home.get("owners") or ())
        taken = {e["entity_id"].split(".", 1)[1] for e in home["entities"]}
        name = _random_entity_name(
            capability,
            area,
            0,
            index,
            rng,
            taken=taken,
            **({"owners": owners} if owners else {}),
        )
        home["entities"].append(
            make_entity(
                name=name,
                capability=capability,
                area=area,
                floor=floor,
                rng=rng,
                features=incapable_features or default_features[:1],
            )
        )
        return "area", "ambiguity", request_intent, removed_tools

    if family == "aliases":
        return "individual", "alias_distractor", request_intent, removed_tools

    return "individual", "ordinary", request_intent, removed_tools


_FAMILY_GRAPH_CONSTRAINTS = frozenset({
    "clarify",
    "follow_up",
    "correction",
    "junk",
    "absence",
    "unavailable",
    "unsupported",
    "multi_action",
    "exclusion",
    "aliases",
})


_TIMER_PAIR_RATE = 0.2


def _is_timer_pair(index: int, seed: int) -> bool:
    # Own RNG so choosing a timer pair leaves the existing multi_action draws untouched.
    pair_rng = random.Random(zlib.crc32(f"timer-pair:{index}:{seed}".encode()))
    return pair_rng.random() < _TIMER_PAIR_RATE


_GENERIC_CONTRAST_OPERATIONS = frozenset({"turn_on", "turn_off"})
_GENERIC_CONTRAST_CAPABILITIES = frozenset({"lights", "media_players"})
_GENERIC_CONTRAST_NOUNS = {"lights": ("light",)}
_GENERIC_AREA_FIRST_RATE = 0.6


def _inject_generic_target(
    home: dict[str, Any], cap_entities: list[dict[str, Any]], capability: str, index: int, rng: random.Random,
) -> dict[str, Any] | None:
    area = home["sayso_entity_area"]
    taken = {e["entity_id"].split(".", 1)[1] for e in home["entities"]}
    owners = tuple(home.get("owners") or ())
    name = _random_entity_name(
        capability, area, len(home["entities"]), index, rng, taken=taken,
        **({"owners": owners} if owners else {}),
    )
    if is_satellite_name(name):
        return None
    entity = make_entity(
        name=name, capability=capability, area=area,
        floor=home_areas(home)[1].get(area, "Main Floor"), rng=rng,
    )
    home["entities"].append(entity)
    cap_entities.append(entity)
    return entity


def _generic_contrast_target(
    home: dict[str, Any], cap_entities: list[dict[str, Any]], capability: str, operation: str,
    index: int, seed: int,
) -> tuple[dict[str, Any], str] | None:
    if capability not in _GENERIC_CONTRAST_CAPABILITIES or operation not in _GENERIC_CONTRAST_OPERATIONS:
        return None
    rng = random.Random(zlib.crc32(f"generic-contrast:{index}:{seed}".encode()))
    if rng.random() >= GENERIC_CONTRAST_RATE:
        return None
    area = home["sayso_entity_area"]
    domain = CAPABILITIES[capability].domain
    if not any(e["area"] == area and e["domain"] != domain for e in home["entities"]):
        return None
    in_area = [e for e in home["entities"] if e["area"] == area and e["domain"] == domain]
    if not in_area:
        target = _inject_generic_target(home, cap_entities, capability, index, rng)
        if target is None:
            return None
    elif len(in_area) == 1 and any(e is in_area[0] for e in cap_entities):
        target = in_area[0]
    else:
        return None
    if is_satellite(target) or not entities_supporting([target], capability, operation):
        return None
    if capability == "media_players":
        noun = target.get("device_class") or "tv"
    else:
        noun = rng.choice(_GENERIC_CONTRAST_NOUNS[capability])
    if rng.random() < _GENERIC_AREA_FIRST_RATE:
        phrase = f"the {area.lower()} {noun}"
    else:
        phrase = f"the {noun} in the {area.lower()}"
    if not generic_wording_is_unique(home["entities"], target, area, noun, phrase):
        return target, target["name"]
    return target, phrase


SWITCH_SPOKEN_AS_LIGHT_NAMES = (
    "Christmas star",
    "Garland",
    "Marquee sign",
    "Porch lantern",
    "Window candle",
    "Fairy string",
)


def _switch_spoken_as_light(
    home: dict[str, Any],
    cap_entities: list[dict[str, Any]],
    index: int,
    seed: int,
) -> tuple[dict[str, Any], str] | None:
    rng = random.Random(zlib.crc32(f"switch-spoken-as-light:{index}:{seed}".encode()))
    area = home["sayso_entity_area"]
    taken_slugs = {e["entity_id"].split(".", 1)[1] for e in home["entities"]}
    taken_names = {name.casefold() for entity in home["entities"] for name in names_of(entity)}
    reserved = _reserved_names()
    names = list(SWITCH_SPOKEN_AS_LIGHT_NAMES)
    rng.shuffle(names)
    for name in names:
        lowered = name.casefold()
        if lowered in reserved or lowered in taken_names or _slug(name) in taken_slugs:
            continue
        if is_satellite_name(name):
            continue
        phrases = (f"the {name} light", f"{name} light", f"the {name} lights", f"{name} lights")
        if any(names_other_device(home["entities"], {"name": name}, phrase) for phrase in phrases):
            continue
        entity = make_entity(
            name=name,
            capability="switches",
            area=area,
            floor=home_areas(home)[1].get(area, "Main Floor"),
            rng=rng,
            features=_ENTITY_TEMPLATES["switches"][2],
        )
        home["entities"].append(entity)
        cap_entities.append(entity)
        return entity, rng.choice(phrases)
    return None


def pick_target(
    cap_entities: list[dict[str, Any]], index: int, usage: Counter[str] | None
) -> dict[str, Any]:
    rotation = index % len(cap_entities)
    rotated = cap_entities[rotation:] + cap_entities[:rotation]
    if usage is None:
        return rotated[0]
    return min(rotated, key=lambda entity: usage[entity["name"]])


def _near_miss_score(entity: dict[str, Any], in_area: list[dict[str, Any]]) -> int:
    tokens = set(entity["name"].lower().split())
    return max(
        (len(tokens & set(other["name"].lower().split()))
         for other in in_area if other is not entity),
        default=0,
    )


def build_scenario(
    *,
    index: int,
    seed: int,
    capability: str,
    operation: str,
    home_size: int,
    targeting: str = "individual",
    robustness: str = "ordinary",
    split: str = "train",
    attempt: int = 0,
    home: dict[str, Any] | None = None,
    inject_missing: bool = True,
    target_usage: Counter[str] | None = None,
    request_intent: dict[str, Any] | None = None,
    family: str | None = None,
    bare_name_rate: float = 0.0,
    switch_spoken_as_light_rate: float = 0.0,
) -> dict[str, Any]:
    rng = random.Random(
        (seed << 20)
        ^ (index << 8)
        ^ (attempt << 4)
        ^ zlib.crc32(capability.encode())
        ^ zlib.crc32(operation.encode())
    )
    generated_home = home is None
    if home is None:
        home = generate_home(index, home_size, rng, bare_name_rate=bare_name_rate)
    if family == "datetime":
        scenario: dict[str, Any] = {
            "scenario_index": index,
            "attempt": attempt,
            "seed": seed,
            "split": split,
            "capability": "datetime",
            "operation": "query_time",
            "targeting": "context",
            "robustness": "datetime",
            "request_intent": None,
            "family": "datetime",
            "removed_tools": [],
            "home": home,
            "target_entity": None,
            "target_index": 0,
            "area": home["sayso_entity_area"],
            "floor": None,
            "excluded_names": [],
            "provenance": {
                "generator": "sayso_synthetic_v3",
                "capability": "datetime",
                "operation": "query_time",
                "home_size": home_size,
            },
        }
        scenario["expected"] = gold_from_scenario(scenario, rng)
        scenario["semantic_id"] = semantic_id(scenario)
        scenario["tier"] = 0
        return scenario
    spoken_steer = False
    if (
        switch_spoken_as_light_rate
        and generated_home
        and robustness == "ordinary"
        and targeting == "individual"
        and family in {None, "ordinary"}
    ):
        steer_rng = random.Random(zlib.crc32(f"switch-spoken-as-light:{index}:{seed}".encode()))
        if steer_rng.random() < switch_spoken_as_light_rate:
            capability = "switches"
            if operation not in {"turn_on", "turn_off"}:
                operation = "turn_on" if steer_rng.random() < 0.5 else "turn_off"
            spoken_steer = True
    removed_tools: list[str] = []
    if family in _FAMILY_GRAPH_CONSTRAINTS:
        targeting, robustness, request_intent, removed_tools = configure_family_scenario(
            home, capability, operation, family, rng, index,
        )
        if family in {"absence", "unsupported"} or (
            capability == "media_players" and family in {"clarify", "follow_up"}
        ):
            inject_missing = False
    cap_entities = entities_of_capability(home, capability)
    if capability == "timers":
        cap_entities = []
    else:
        cap_entities = entities_supporting(cap_entities, capability, operation)
        if inject_missing and not cap_entities and operation not in {"cancel_all"}:
            areas, floors = home_areas(home)
            allowed = device_areas(capability, areas) or areas
            area = rng.choice(allowed)
            floor = floors.get(area, "Main Floor")
            owners = tuple(home.get("owners") or ())
            name = _random_entity_name(
                capability, area, 0, index, rng,
                taken={e["entity_id"].split(".", 1)[1] for e in home["entities"]},
                **({"owners": owners} if owners else {}),
            )
            needed = set(_ENTITY_TEMPLATES[capability][2]) | set(required_features(capability, operation))
            injected = make_entity(
                name=name,
                capability=capability,
                area=area,
                floor=floor,
                rng=rng,
                features=tuple(sorted(needed)),
            )
            home["entities"].append(injected)
            cap_entities = [injected]
    remove_canonical_alias_collisions(home["entities"])
    if family == "correction":
        non_area = [
            entity for entity in cap_entities
            if not entity_name_contains_area(entity) and not is_satellite(entity)
        ]
        if non_area:
            cap_entities = non_area
    if robustness == "alias_distractor":
        usable = [entity for entity in cap_entities if _usable_aliases(entity, home)]
        if usable:
            cap_entities = usable
    generic = None
    if generated_home and robustness == "ordinary" and family in {None, "ordinary"} and cap_entities:
        generic = _generic_contrast_target(home, cap_entities, capability, operation, index, seed)
    spoken_as_light = None
    if spoken_steer and generic is None:
        spoken_as_light = _switch_spoken_as_light(home, cap_entities, index, seed)
    if generic is not None:
        target_entity = generic[0]
    elif spoken_as_light is not None:
        target_entity = spoken_as_light[0]
    else:
        target_entity = pick_target(cap_entities, index, target_usage) if cap_entities else None
    scenario: dict[str, Any] = {
        "scenario_index": index,
        "attempt": attempt,
        "seed": seed,
        "split": split,
        "capability": capability,
        "operation": operation,
        "targeting": targeting,
        "robustness": robustness,
        "request_intent": request_intent,
        "family": family,
        "removed_tools": removed_tools,
        "home": home,
        "target_entity": target_entity,
        "target_index": (
            next(i for i, e in enumerate(cap_entities) if e is target_entity)
            if target_entity else 0
        ),
        "area": target_entity["area"] if target_entity else home["sayso_entity_area"],
        "floor": target_entity["floor"] if target_entity else None,
        "excluded_names": [],
        "provenance": {
            "generator": "sayso_synthetic_v3",
            "capability": capability,
            "operation": operation,
            "home_size": home_size,
        },
    }
    if generic is not None:
        scenario["spoken_targets"] = {generic[0]["name"]: generic[1]}
    if spoken_as_light is not None:
        scenario["spoken_targets"] = {spoken_as_light[0]["name"]: spoken_as_light[1]}
    if robustness == "exclusion" and len(cap_entities) >= 2:
        in_area = [e for e in cap_entities if e["area"] == home["sayso_entity_area"]]
        if len(in_area) >= 3 and rng.random() < 0.6:
            top = max(_near_miss_score(entity, in_area) for entity in in_area)
            kept = rng.choice([e for e in in_area if _near_miss_score(e, in_area) == top])
            scenario["target_entities"] = [e for e in in_area if e is not kept]
            scenario["excluded_names"] = [kept["name"]]
            scenario["exclusion_scope"] = f"the {kept['area'].lower()} {_plural(kept['domain'])}"
            scenario["spoken_targets"] = {e["name"]: scenario["exclusion_scope"] for e in scenario["target_entities"]}
        else:
            scenario["target_entities"] = cap_entities[:2]
            scenario["excluded_names"] = [cap_entities[2]["name"]] if len(cap_entities) > 2 else []
    if robustness == "multi_action" and len(cap_entities) >= 2:
        if _is_timer_pair(index, seed):
            scenario["target_entities"] = [target_entity]
            scenario["timer_companion"] = True
        else:
            others = [e for e in home["entities"]
                      if capability != "scripts" and e["capability"] != capability
                      and trainable_operations(CAPABILITIES[e["capability"]])]
            scenario["target_entities"] = [target_entity, rng.choice(others)] if others else cap_entities[:2]
        scenario["targeting"] = "multiple"
    scenario["expected"] = gold_from_scenario(scenario, rng)
    if robustness == "alias_distractor" and target_entity:
        siblings = [
            entity
            for entity in home["entities"]
            if entity is not target_entity
            and entity["domain"] == target_entity["domain"]
            and entity["area"] == target_entity["area"]
        ]
        if not siblings:
            floors = home_areas(home)[1]
            floor = floors.get(target_entity["area"], "Main Floor")
            owners = tuple(home.get("owners") or ())
            in_area = [
                entity
                for entity in home["entities"]
                if entity["domain"] == target_entity["domain"]
                and entity["area"] == target_entity["area"]
            ]
            taken = {e["entity_id"].split(".", 1)[1] for e in home["entities"]}
            name = _random_entity_name(
                capability,
                target_entity["area"],
                len(in_area),
                index,
                rng,
                taken=taken,
                **({"owners": owners} if owners else {}),
            )
            home["entities"].append(
                make_entity(
                    name=name,
                    capability=capability,
                    area=target_entity["area"],
                    floor=floor,
                    rng=rng,
                    features=_ENTITY_TEMPLATES[capability][2],
                )
            )
            remove_canonical_alias_collisions(home["entities"])
        aliases = _usable_aliases(target_entity, home)
        if aliases:
            scenario["spoken_targets"] = {target_entity["name"]: rng.choice(aliases)}
    if target_entity and robustness != "exclusion" and not scenario.get("spoken_targets"):
        suffix_rng = random.Random(zlib.crc32(f"suffix:{seed}:{index}:{attempt}".encode()))
        suffix = suffix_alias(target_entity["name"])
        if suffix and not suffix_collides(suffix, target_entity, home["entities"]) and suffix_rng.random() < SUFFIX_SPOKEN_RATE:
            scenario["spoken_targets"] = {target_entity["name"]: suffix}
    scenario["semantic_id"] = semantic_id(scenario)
    scenario["tier"] = CAPABILITIES[capability].tier
    return scenario


def pick_targeting(cap: CapabilitySpec, rng: random.Random, robustness: str, operation: str | None = None) -> str:
    if robustness in {"multi_action", "exclusion"}:
        return "multiple"
    if robustness in {"ambiguity", "unavailable"}:
        return "area"
    modes = list(cap.targeting_modes)
    if operation == "clean_area":
        modes = [mode for mode in modes if mode != "floor"]
    if "individual" in modes:
        return rng.choices(modes, weights=[3] + [1] * (len(modes) - 1), k=1)[0]
    return rng.choice(modes)


def pick_robustness(rng: random.Random, ordinary_rate: float = 0.75) -> str:
    if rng.random() < ordinary_rate:
        return "ordinary"
    return rng.choice(
        ("alias_distractor", "similar_name", "large_home", "multi_action", "exclusion", "ambiguity", "unsupported")
    )
