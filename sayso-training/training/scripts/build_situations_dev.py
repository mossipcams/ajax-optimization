#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from generators.homes import holdout_slice, make_entity
from generators.scenarios.core import type_words
from generators.tools import build_call_for_operation, namespaced_tool_name, set_lock_cover_domain
from generators.validation import _static_entities

SEED = 20261022
PER_SITUATION = 30
MIN_AFTER_AGAINST = 15
SITUATIONS = ("type_only_one", "type_only_two", "shared_name", "lock_cover", "full_name")

CAPABILITIES = (
    "lights",
    "fans",
    "switches",
    "media_players",
    "climate",
    "covers",
    "locks",
    "vacuums",
)

ALLOWED_OPS: dict[str, tuple[str, ...]] = {
    "lights": ("turn_on", "turn_off", "set_brightness"),
    "fans": ("turn_on", "turn_off", "set_speed"),
    "switches": ("turn_on", "turn_off"),
    "media_players": ("turn_on", "turn_off", "pause", "play", "mute"),
    "climate": ("turn_on", "turn_off"),
    "covers": ("open", "close", "set_position"),
    "locks": ("lock", "unlock"),
    "vacuums": ("start", "return_home"),
}

UTTERANCE_TEMPLATES: dict[str, tuple[str, ...]] = {
    "turn_on": (
        "turn on the {slot}",
        "switch the {slot} on",
        "could you get the {slot} on",
        "please turn the {slot} on",
        "I need the {slot} on",
    ),
    "turn_off": (
        "turn off the {slot}",
        "switch the {slot} off",
        "could you shut the {slot} off",
        "please turn the {slot} off",
        "kill the {slot} for me",
    ),
    "set_brightness": (
        "set the {slot} to {brightness} percent",
        "dim the {slot} to {brightness} percent",
        "bring the {slot} up to {brightness} percent",
        "make the {slot} {brightness} percent",
        "can you set the {slot} at {brightness} percent",
    ),
    "set_speed": (
        "set the {slot} to {speed} percent",
        "run the {slot} at {speed} percent",
        "crank the {slot} to {speed} percent",
        "slow the {slot} to {speed} percent",
        "put the {slot} on {speed} percent",
    ),
    "pause": (
        "pause the {slot}",
        "hold the {slot}",
        "stop the {slot} for a sec",
        "could you pause the {slot}",
        "please pause what's on the {slot}",
    ),
    "play": (
        "resume the {slot}",
        "unpause the {slot}",
        "start playing on the {slot}",
        "keep the {slot} going",
        "could you resume the {slot}",
    ),
    "mute": (
        "mute the {slot}",
        "silence the {slot}",
        "turn the {slot} mute on",
        "could you mute the {slot}",
        "please mute the {slot}",
    ),
    "open": (
        "open the {slot}",
        "raise the {slot}",
        "pull up the {slot}",
        "could you open the {slot}",
        "please open the {slot}",
    ),
    "close": (
        "close the {slot}",
        "shut the {slot}",
        "pull down the {slot}",
        "could you close the {slot}",
        "please shut the {slot}",
    ),
    "set_position": (
        "set the {slot} to {position} percent",
        "move the {slot} to {position} percent",
        "put the {slot} at {position} percent",
        "set the {slot} around {position} percent",
        "could you set the {slot} to {position} percent",
    ),
    "lock": (
        "lock the {slot}",
        "bolt the {slot}",
        "secure the {slot}",
        "could you lock the {slot}",
        "please lock the {slot}",
    ),
    "unlock": (
        "unlock the {slot}",
        "unbolt the {slot}",
        "release the {slot}",
        "could you unlock the {slot}",
        "please unlock the {slot}",
    ),
    "start": (
        "start the {slot}",
        "send the {slot} out",
        "get the {slot} going",
        "could you start the {slot}",
        "please run the {slot}",
    ),
    "return_home": (
        "send the {slot} back to base",
        "dock the {slot}",
        "bring the {slot} home",
        "could you send the {slot} back",
        "please return the {slot} to base",
    ),
}

SHARED_TYPE_PAIRS: tuple[tuple[str, str], ...] = (
    ("lights", "media_players"),
    ("covers", "lights"),
    ("fans", "lights"),
    ("climate", "lights"),
    ("switches", "lights"),
    ("climate", "media_players"),
    ("fans", "covers"),
    ("media_players", "climate"),
)

SHARED_VERB_TRIPLES: tuple[tuple[str, str, str], ...] = (
    ("locks", "lights", "lock"),
    ("locks", "media_players", "unlock"),
    ("media_players", "lights", "pause"),
    ("media_players", "switches", "play"),
    ("covers", "lights", "open"),
    ("covers", "fans", "close"),
    ("locks", "covers", "lock"),
    ("media_players", "fans", "pause"),
)

LOCK_NAMES = (
    "{area} Door Lock",
    "{area} Garage Door Lock",
    "{area} Front Door Lock",
    "{area} Back Door Lock",
    "{owner} Keypad Lock",
    "{area} Smart Deadbolt",
    "{area} Gate Latch",
    "{area} Nuki Lock",
    "{owner} Door Lock",
    "{area} Side Door Lock",
)

COVER_NAMES = (
    "{area} Curtains",
    "{area} Shades",
    "{area} Roman Blind",
    "{area} Venetian Blind",
    "{area} Shutter",
    "{owner} Curtains",
    "{area} Garage Door",
    "{area} Window Shades",
    "{area} Eve Shutter",
    "{owner} Roman Blind",
)

SHARED_WORDS = ("Panel", "Hub", "Unit", "Station", "Centre", "Console")


def _pools() -> dict[str, frozenset[str]]:
    return holdout_slice()


def _sorted(pool: frozenset[str]) -> list[str]:
    return sorted(pool)


def _pick(rng: random.Random, values: Any) -> Any:
    return rng.choice(sorted(values) if isinstance(values, frozenset) else values)


def _fallback_type_words(entity: dict[str, Any]) -> list[str]:
    capability = entity.get("capability") or ""
    device_class = (entity.get("device_class") or "").casefold()
    name_cf = entity.get("name", "").casefold()
    if capability == "media_players":
        by_class = {
            "tv": ["tv", "television"],
            "speaker": ["speaker"],
            "receiver": ["receiver"],
            "projector": ["projector"],
        }
        return by_class.get(device_class, [device_class or "tv"])
    if capability == "covers":
        if "shutter" in name_cf or device_class == "shutter":
            return ["shutter"]
        if device_class in {"curtain", "shade", "garage", "blind"}:
            return list(type_words(entity)) or [device_class]
        return ["blind"]
    if capability == "switches":
        if "switch" in name_cf:
            return ["switch"]
        if any(word in name_cf for word in ("plug", "socket", "relay")):
            return ["plug", "outlet"]
        if device_class == "outlet":
            return ["plug", "outlet"]
        return ["switch"]
    if capability == "locks":
        if "deadbolt" in name_cf:
            return ["deadbolt", "lock"]
        if "latch" in name_cf:
            return ["latch", "lock"]
        return ["lock"]
    return list(type_words(entity))


def _type_only_words(entity: dict[str, Any], capability: str, operation: str) -> list[str]:
    if capability == "switches":
        return _fallback_type_words(entity)
    words = list(type_words(entity)) or _fallback_type_words(entity)
    if capability == "locks" and operation not in {"lock", "unlock"}:
        words = [word for word in words if word != "door"]
    if capability == "lights":
        words = [word for word in words if word != "lights"]
    return words


def _word_fits(entity: dict[str, Any], capability: str, operation: str, spoken: str) -> bool:
    spoken_cf = spoken.casefold()
    for word in _type_only_words(entity, capability, operation):
        if word.casefold() == spoken_cf:
            return True
        for token in word.casefold().split():
            if token == spoken_cf:
                return True
    return False


def _profile(capability: str, area: str, owner: str, variant: int, include_type: bool) -> tuple[str, str | None]:
    if capability == "lights":
        if include_type:
            choices = (f"{area} Ceiling Light", f"{area} Wall Light", f"{area} Pendant Light")
        else:
            choices = (f"{area} Sconce", f"{owner} Sconce", f"{area} Pendant")
        return choices[variant % len(choices)], None
    if capability == "fans":
        if include_type:
            choices = (f"{area} Ceiling Fan", f"{area} Pedestal Fan")
        else:
            choices = (f"{area} Breeze", f"{owner} Breeze")
        return choices[variant % len(choices)], None
    if capability == "switches":
        if include_type:
            return (f"{area} Wall Switch", "switch")
        choices = (f"{area} Mains Relay", f"{area} Extension Socket", f"{owner} Smart Plug")
        return (choices[variant % len(choices)], "outlet")
    if capability == "media_players":
        profiles = (
            (f"{area} TV", "tv"),
            (f"{area} Television", "tv"),
            (f"{area} Speaker", "speaker"),
            (f"{area} Soundbar", "speaker"),
            (f"{area} Projector", "projector"),
        )
        if include_type:
            return profiles[variant % 2]
        quiet = (
            (f"{area} Bose System", "speaker"),
            (f"{area} Stereo Amplifier", "receiver"),
            (f"{area} Denon Unit", "receiver"),
        )
        return quiet[variant % len(quiet)]
    if capability == "climate":
        if include_type:
            return (f"{area} Thermostat", None)
        return (f"{area} Radiator Valve", None)
    if capability == "covers":
        profiles = (
            (f"{area} Roman Blind", "blind"),
            (f"{area} Curtains", "curtain"),
            (f"{area} Shades", "shade"),
            (f"{area} Shutter", "shutter"),
            (f"{area} Garage Door", "garage"),
        )
        return profiles[variant % len(profiles)]
    if capability == "locks":
        if include_type:
            return (f"{area} Door Lock", "door")
        return (f"{area} Nuki", "door")
    if capability == "vacuums":
        if include_type:
            return (f"{area} Robot Vacuum", None)
        return (f"{area} Mop Robot", None)
    raise KeyError(capability)


def _entity(
    rng: random.Random,
    name: str,
    capability: str,
    area: str,
    device_class: str | None = None,
) -> dict[str, Any]:
    return make_entity(
        name=name,
        capability=capability,
        area=area,
        floor="Main Floor",
        rng=rng,
        device_class=device_class,
    )


def _rooms(rng: random.Random, pools: dict[str, frozenset[str]]) -> list[str]:
    return rng.sample(_sorted(pools["areas"]), rng.randint(4, 6))


def _make_home(home_id: str, satellite: str, rooms: list[str], entities: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "home_id": home_id,
        "satellite_area": satellite,
        "sayso_entity_area": satellite,
        "areas": {room: [] for room in rooms},
        "area_aliases": {room: [] for room in rooms},
        "entities": entities,
    }


def _unique_name(name: str, taken: set[str]) -> bool:
    key = name.casefold()
    if key in taken:
        return False
    taken.add(key)
    return True


def _add_fillers(
    rng: random.Random,
    pools: dict[str, frozenset[str]],
    rooms: list[str],
    entities: list[dict[str, Any]],
    taken: set[str],
    target_size: int,
    exclude: set[str],
) -> None:
    filler_caps = [cap for cap in CAPABILITIES if cap not in exclude]
    attempts = 0
    owner = _pick(rng, pools["owners"])
    while len(entities) < target_size and attempts < 240:
        attempts += 1
        capability = rng.choice(filler_caps)
        area = rng.choice(rooms)
        name, device_class = _profile(capability, area, owner, attempts, rng.random() < 0.5)
        if not _unique_name(name, taken):
            continue
        entities.append(_entity(rng, name, capability, area, device_class))


def _namespaced_call(
    entity: dict[str, Any],
    capability: str,
    operation: str,
    rng: random.Random,
    extras: dict[str, int] | None = None,
) -> dict[str, Any]:
    set_lock_cover_domain(True)
    try:
        raw = build_call_for_operation(entity, capability, operation, rng)
    finally:
        set_lock_cover_domain(False)
    arguments = dict(raw["arguments"])
    for extra_key, argument_key in (("brightness", "brightness"), ("speed", "percentage"), ("position", "position")):
        if extras and extra_key in extras and argument_key in arguments:
            arguments[argument_key] = extras[extra_key]
    return {"name": namespaced_tool_name(raw["name"]), "arguments": arguments}


def _action_expected(call: dict[str, Any]) -> dict[str, Any]:
    return {
        "response_type": "action",
        "calls": [call],
        "clarification": None,
        "forbidden_entities": [],
        "spoken_aliases": {},
    }


def _case(case_id: str, situation: str, home_id: str, utterance: str, expected: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": case_id,
        "category": situation,
        "tags": ["situations_dev", situation],
        "household": home_id,
        "utterance": utterance,
        "unavailable": None,
        "expected": expected,
        "provenance": {"source": "training/scripts/build_situations_dev.py", "seed": SEED, "situation": situation},
    }


def _template_utterance(
    rng: random.Random,
    operation: str,
    slot: str,
    *,
    brightness: int | None = None,
    speed: int | None = None,
    position: int | None = None,
) -> str:
    pattern = rng.choice(UTTERANCE_TEMPLATES[operation])
    if re.match(r"[A-Za-z]+'s\b", slot):
        pattern = pattern.replace("the {slot}", "{slot}")
    values: dict[str, Any] = {"slot": slot}
    if brightness is not None:
        values["brightness"] = brightness
    if speed is not None:
        values["speed"] = speed
    if position is not None:
        values["position"] = position
    return pattern.format(**values)


def _extras(rng: random.Random, operation: str) -> dict[str, int]:
    if operation == "set_brightness":
        return {"brightness": rng.choice((25, 40, 55, 70, 85))}
    if operation == "set_speed":
        return {"speed": rng.choice((25, 40, 55, 70, 85))}
    if operation == "set_position":
        return {"position": rng.choice((10, 20, 30, 40, 50, 60, 70, 80))}
    return {}


def _spoken_slot(
    entity: dict[str, Any],
    capability: str,
    operation: str,
    rng: random.Random,
    *,
    avoid_in_name: bool = False,
) -> str:
    words = _type_only_words(entity, capability, operation)
    if avoid_in_name:
        name_cf = entity["name"].casefold()
        words = [word for word in words if not any(part in name_cf for part in word.casefold().split())]
    if not words:
        words = _type_only_words(entity, capability, operation)
    if not words:
        raise ValueError("no spoken words")
    return rng.choice(words)


def _capabilities_of(home: dict[str, Any], capability: str) -> list[dict[str, Any]]:
    return [entity for entity in home["entities"] if entity["capability"] == capability]


def _spoken_from_type_utterance(utterance: str) -> str:
    lowered = utterance.casefold()
    best = ""
    for operation_templates in UTTERANCE_TEMPLATES.values():
        for pattern in operation_templates:
            if "{slot}" not in pattern:
                continue
            prefix = pattern.split("{slot}")[0]
            if lowered.startswith(prefix.casefold()):
                tail = utterance[len(prefix) :].strip()
                spoken = re.sub(r"[^A-Za-z ].*$", "", tail).strip()
                spoken = spoken.split()[0] if spoken else ""
                if len(spoken) > len(best):
                    best = spoken
    if best:
        return best
    parts = re.findall(r"[A-Za-z]+", utterance)
    return parts[-1] if parts else ""


def _check_case(case: dict[str, Any], home: dict[str, Any], capability: str, operation: str) -> None:
    situation = case["tags"][-1]
    expected = case["expected"]
    if home["home_id"] != case["household"]:
        raise ValueError(f"household mismatch for {case['id']}")
    if not 12 <= len(home["entities"]) <= 25:
        raise ValueError(f"home size out of range for {case['id']}")
    if operation not in ALLOWED_OPS.get(capability, ()):
        raise ValueError(f"operation not allowed for {case['id']}")
    if situation in {"type_only_one", "type_only_two"}:
        spoken = _spoken_from_type_utterance(case["utterance"])
        if not _word_fits(_capabilities_of(home, capability)[0], capability, operation, spoken):
            raise ValueError(f"spoken word mismatch for {case['id']}")
    if situation == "type_only_one":
        targets = _capabilities_of(home, capability)
        if len(targets) != 1 or expected["response_type"] != "action" or len(expected["calls"]) != 1:
            raise ValueError(f"type_only_one shape for {case['id']}")
        if expected["calls"][0]["arguments"]["name"] != targets[0]["name"]:
            raise ValueError(f"type_only_one target for {case['id']}")
    elif situation == "type_only_two":
        spoken = _spoken_from_type_utterance(case["utterance"])
        if not all(_word_fits(entity, capability, operation, spoken) for entity in _capabilities_of(home, capability)):
            raise ValueError(f"type_only_two word fit for {case['id']}")
        targets = _capabilities_of(home, capability)
        if len(targets) != 2 or expected["response_type"] != "clarification" or expected["calls"]:
            raise ValueError(f"type_only_two shape for {case['id']}")
        if any(entity["area"] == home["satellite_area"] for entity in targets):
            raise ValueError(f"type_only_two satellite for {case['id']}")
        if {entity["name"] for entity in targets} != set(expected["clarification"]["candidates"]):
            raise ValueError(f"type_only_two candidates for {case['id']}")
    elif situation == "shared_name":
        if expected["response_type"] != "action" or len(expected["calls"]) != 1:
            raise ValueError(f"shared_name shape for {case['id']}")
        name = expected["calls"][0]["arguments"]["name"]
        sharing = [entity for entity in home["entities"] if entity["name"] == name]
        if len(sharing) != 2 or len({entity["capability"] for entity in sharing}) != 2:
            raise ValueError(f"shared_name sharing for {case['id']}")
        domain = expected["calls"][0]["arguments"].get("domain")
        target = next(entity for entity in sharing if entity["domain"] == (domain or [None])[0])
        if domain != [target["domain"]]:
            raise ValueError(f"shared_name domain for {case['id']}")
    elif situation == "lock_cover":
        args = expected["calls"][0]["arguments"]
        targets = [entity for entity in home["entities"] if entity["name"] == args.get("name")]
        if len(targets) != 1 or args.get("domain") != [targets[0]["domain"]]:
            raise ValueError(f"lock_cover target for {case['id']}")
    elif situation == "full_name":
        name = expected["calls"][0]["arguments"].get("name")
        if not name or name.casefold() not in case["utterance"].casefold():
            raise ValueError(f"full_name spoken for {case['id']}")


def _cap_op(index: int) -> tuple[str, str]:
    capability = CAPABILITIES[index % len(CAPABILITIES)]
    operations = ALLOWED_OPS[capability]
    operation = operations[(index // len(CAPABILITIES)) % len(operations)]
    return capability, operation


def _profile_without_spoken(capability: str, area: str, owner: str, variant: int) -> tuple[str, str | None]:
    without: dict[str, tuple[tuple[str, str | None], ...]] = {
        "lights": ((f"{area} Sconce", None), (f"{owner} Sconce", None)),
        "fans": ((f"{area} Breeze", None),),
        "switches": ((f"{area} Mains Relay", "outlet"), (f"{area} Extension Socket", "outlet")),
        "media_players": ((f"{area} Bose System", "speaker"), (f"{area} Stereo Amplifier", "receiver")),
        "climate": ((f"{area} Radiator Valve", None), (f"{area} Underfloor Coil", None)),
        "covers": ((f"{area} Mezzanine Screen", "blind"), (f"{area} Gallery Screen", "blind")),
        "locks": ((f"{area} Nuki", "door"), (f"{owner} Keypad", "door")),
        "vacuums": ((f"{area} Mop Robot", None), (f"{area} Floor Sweeper", None)),
    }
    choices = without[capability]
    return choices[variant % len(choices)]


def _type_only_one(rng: random.Random, pools: dict[str, frozenset[str]], index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    capability, operation = _cap_op(index)
    owner = _pick(rng, pools["owners"])
    rooms = _rooms(rng, pools)
    satellite = rooms[0]
    away_from_satellite = index < 15
    area = rng.choice([room for room in rooms if room != satellite]) if away_from_satellite else rng.choice(rooms)
    entity: dict[str, Any] | None = None
    spoken = ""
    if away_from_satellite:
        for variant in range(8):
            name, device_class = _profile_without_spoken(capability, area, owner, index + variant)
            candidate = _entity(rng, name, capability, area, device_class)
            try:
                spoken = _spoken_slot(candidate, capability, operation, rng, avoid_in_name=True)
            except ValueError:
                continue
            name_cf = candidate["name"].casefold()
            if all(part not in name_cf for part in spoken.casefold().split()):
                entity = candidate
                break
        if entity is None:
            raise ValueError(f"could not build type_only_one without spoken in name for {capability}")
    else:
        name, device_class = _profile(capability, area, owner, index, True)
        entity = _entity(rng, name, capability, area, device_class)
        spoken = _spoken_slot(entity, capability, operation, rng)
    extras = _extras(rng, operation)
    utterance = _template_utterance(rng, operation, spoken, **extras)
    entities = [entity]
    taken = {name.casefold()}
    _add_fillers(rng, pools, rooms, entities, taken, rng.randint(12, 25), {capability})
    home_id = f"situations_dev_type_only_one_{index:02d}"
    home = _make_home(home_id, satellite, rooms, entities)
    call = _namespaced_call(entity, capability, operation, rng, extras)
    case = _case(
        f"situations_dev_{index + 1:04d}",
        "type_only_one",
        home_id,
        utterance,
        _action_expected(call),
    )
    _check_case(case, home, capability, operation)
    return case, home


def _type_only_two(rng: random.Random, pools: dict[str, frozenset[str]], index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    capability, operation = _cap_op(index)
    owner = _pick(rng, pools["owners"])
    rooms = _rooms(rng, pools)
    satellite = rooms[0]
    away = [room for room in rooms if room != satellite]
    areas = rng.sample(away, 2)
    variant = index % 5
    entities: list[dict[str, Any]] = []
    taken: set[str] = set()
    for area in areas:
        name, device_class = _profile(capability, area, owner, variant, index % 2 == 0)
        if not _unique_name(name, taken):
            name = f"{name} {rng.choice(('North', 'South'))}"
            _unique_name(name, taken)
        entities.append(_entity(rng, name, capability, area, device_class))
    spoken = _spoken_slot(entities[0], capability, operation, rng)
    if not all(_word_fits(entity, capability, operation, spoken) for entity in entities):
        spoken = next(word for word in _type_only_words(entities[0], capability, operation) if all(
            _word_fits(entity, capability, operation, word) for entity in entities
        ))
    extras = _extras(rng, operation)
    utterance = _template_utterance(rng, operation, spoken, **extras)
    _add_fillers(rng, pools, rooms, entities, taken, rng.randint(12, 25), {capability})
    home_id = f"situations_dev_type_only_two_{index:02d}"
    home = _make_home(home_id, satellite, rooms, entities)
    candidates = [entity["name"] for entity in entities if entity["capability"] == capability]
    expected = {
        "response_type": "clarification",
        "calls": [],
        "clarification": {"candidates": candidates},
        "forbidden_entities": [],
        "spoken_aliases": {},
    }
    case = _case(f"situations_dev_{index + 1:04d}", "type_only_two", home_id, utterance, expected)
    _check_case(case, home, capability, operation)
    return case, home


def _pair_target_operation(target_cap: str, index: int) -> str:
    operations = ALLOWED_OPS[target_cap]
    return operations[index % len(operations)]


def _shared_name(rng: random.Random, pools: dict[str, frozenset[str]], index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    use_verb = index % 2 == 1 and index // 2 < len(SHARED_VERB_TRIPLES)
    if use_verb:
        target_cap, other_cap, operation = SHARED_VERB_TRIPLES[index // 2 % len(SHARED_VERB_TRIPLES)]
        style = "verb"
    else:
        target_cap, other_cap = SHARED_TYPE_PAIRS[index % len(SHARED_TYPE_PAIRS)]
        operation = _pair_target_operation(target_cap, index)
        style = "type"
    rooms = _rooms(rng, pools)
    satellite = rooms[0]
    same_room = index % 3 != 0
    area_a = rng.choice(rooms)
    area_b = area_a if same_room else rng.choice([room for room in rooms if room != area_a])
    shared = f"{area_a} {rng.choice(SHARED_WORDS)}"
    owner = _pick(rng, pools["owners"])
    _, target_dc = _profile(target_cap, area_a, owner, index, True)
    _, other_dc = _profile(other_cap, area_b, owner, index + 3, True)
    target_entity = _entity(rng, shared, target_cap, area_a, target_dc)
    other_entity = _entity(rng, shared, other_cap, area_b, other_dc)
    entities = [target_entity, other_entity]
    taken = {shared.casefold()}
    _add_fillers(rng, pools, rooms, entities, taken, rng.randint(12, 25), {target_cap, other_cap})
    home_id = f"situations_dev_shared_name_{index:02d}"
    home = _make_home(home_id, satellite, rooms, entities)
    extras = _extras(rng, operation)
    if style == "verb":
        utterance = _template_utterance(rng, operation, shared.lower(), **extras)
    else:
        type_word = _spoken_slot(target_entity, target_cap, operation, rng)
        utterance = _template_utterance(rng, operation, f"{shared.lower()} {type_word}", **extras)
    call = _namespaced_call(target_entity, target_cap, operation, rng, extras)
    case = _case(f"situations_dev_{index + 1:04d}", "shared_name", home_id, utterance, _action_expected(call))
    _check_case(case, home, target_cap, operation)
    return case, home


def _lock_cover(rng: random.Random, pools: dict[str, frozenset[str]], index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    is_lock = index % 2 == 0
    capability = "locks" if is_lock else "covers"
    operation = rng.choice(ALLOWED_OPS[capability])
    rooms = _rooms(rng, pools)
    satellite = rooms[0]
    area = rng.choice(rooms)
    owner = _pick(rng, pools["owners"])
    if is_lock:
        name = rng.choice(LOCK_NAMES).format(area=area, owner=owner)
    else:
        name = rng.choice(COVER_NAMES).format(area=area, owner=owner)
    device_class = "door" if is_lock else media_class_for_cover_name(name)
    entity = _entity(rng, name, capability, area, device_class)
    extras = _extras(rng, operation)
    utterance = _template_utterance(rng, operation, name.lower(), **extras)
    entities = [entity]
    taken = {name.casefold()}
    _add_fillers(rng, pools, rooms, entities, taken, rng.randint(12, 25), {capability})
    home_id = f"situations_dev_lock_cover_{index:02d}"
    home = _make_home(home_id, satellite, rooms, entities)
    call = _namespaced_call(entity, capability, operation, rng, extras)
    case = _case(f"situations_dev_{index + 1:04d}", "lock_cover", home_id, utterance, _action_expected(call))
    _check_case(case, home, capability, operation)
    return case, home


def media_class_for_cover_name(name: str) -> str:
    lowered = name.casefold()
    if "curtain" in lowered:
        return "curtain"
    if "shade" in lowered:
        return "shade"
    if "garage" in lowered:
        return "garage"
    if "shutter" in lowered:
        return "shutter"
    return "blind"


def _full_name(rng: random.Random, pools: dict[str, frozenset[str]], index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    capability, operation = _cap_op(index)
    owner = _pick(rng, pools["owners"])
    rooms = _rooms(rng, pools)
    satellite = rooms[0]
    area = rng.choice(rooms)
    name, device_class = _profile(capability, area, owner, index, index % 2 == 0)
    entity = _entity(rng, name, capability, area, device_class)
    extras = _extras(rng, operation)
    utterance = _template_utterance(rng, operation, name.lower(), **extras)
    entities = [entity]
    taken = {name.casefold()}
    _add_fillers(rng, pools, rooms, entities, taken, rng.randint(12, 25), {capability})
    home_id = f"situations_dev_full_name_{index:02d}"
    home = _make_home(home_id, satellite, rooms, entities)
    call = _namespaced_call(entity, capability, operation, rng, extras)
    case = _case(f"situations_dev_{index + 1:04d}", "full_name", home_id, utterance, _action_expected(call))
    _check_case(case, home, capability, operation)
    return case, home


GENERATORS = {
    "type_only_one": _type_only_one,
    "type_only_two": _type_only_two,
    "shared_name": _shared_name,
    "lock_cover": _lock_cover,
    "full_name": _full_name,
}


def _generate(situation: str, seed: int, index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = random.Random(f"{situation}:{index}:{seed}")
    return GENERATORS[situation](rng, _pools(), index)


_STOPWORDS = frozenset({"the", "a", "my", "please"})


def _names_from_system(system: str) -> list[str]:
    try:
        entries = _static_entities(system)
    except Exception:
        return []
    names: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        for value in [*entry.get("names", []), *entry.get("areas", [])]:
            if value and value.casefold() not in seen:
                seen.add(value.casefold())
                names.append(value)
    return names


def _home_names(home: dict[str, Any]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for entity in home.get("entities", []):
        for value in [entity.get("name", ""), *entity.get("aliases", [])]:
            if value and value.casefold() not in seen:
                seen.add(value.casefold())
                names.append(value)
    for value in home.get("areas", {}):
        if value and value.casefold() not in seen:
            seen.add(value.casefold())
            names.append(value)
    return names


def _corpus_masked(path: Path) -> set[str]:
    masked: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                masked.add(_mask(line.strip(), []))
                continue
            if isinstance(row, str):
                masked.add(_mask(row, []))
                continue
            if not isinstance(row, dict):
                continue
            messages = row.get("messages") or []
            system = next(
                (message.get("content") for message in messages if isinstance(message, dict) and message.get("role") == "system" and isinstance(message.get("content"), str)),
                "",
            )
            names = _names_from_system(system) if system else []
            texts = [
                message["content"]
                for message in messages
                if isinstance(message, dict) and message.get("role") == "user" and isinstance(message.get("content"), str)
            ]
            texts.extend(row[key] for key in ("utterance", "user", "prompt", "text", "query") if isinstance(row.get(key), str))
            for text in texts:
                masked.add(_mask(text, names))
    return masked


def _mask(text: str, names: list[str]) -> str:
    words = set(re.findall(r"[a-z0-9]+", text.casefold()))
    candidates: list[str] = []
    seen: set[str] = set()
    for name in names:
        if not name or name.casefold() in seen:
            continue
        seen.add(name.casefold())
        first = re.match(r"[A-Za-z0-9]+", name)
        if first and first.group(0).casefold() in words:
            candidates.append(name)
    masked = text
    if candidates:
        candidates.sort(key=len, reverse=True)
        pattern = re.compile(r"\b(?:" + "|".join(re.escape(candidate) for candidate in candidates) + r")\b", re.IGNORECASE)
        masked = pattern.sub(" <DEVICE> ", masked)
    masked = re.sub(r"\d+(?:\.\d+)?", " <NUM> ", masked)
    return " ".join(token for token in re.findall(r"[a-z0-9<>]+", masked.casefold()) if token not in _STOPWORDS)


def build(out: Path, seed: int = SEED, against: Path | None = None) -> dict[str, Any]:
    dropped: Counter[str] = Counter()
    kept: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    if against is not None:
        pool_limit = 90
        pools: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        for situation in SITUATIONS:
            pools[situation] = [_generate(situation, seed, index) for index in range(pool_limit)]
        corpus_masked = _corpus_masked(against)
        for situation in SITUATIONS:
            selected: list[tuple[dict[str, Any], dict[str, Any]]] = []
            scan = 0
            while len(selected) < PER_SITUATION and scan < pool_limit:
                case, home = pools[situation][scan]
                scan += 1
                if _mask(case["utterance"], _home_names(home)) in corpus_masked:
                    dropped[situation] += 1
                    continue
                selected.append((case, home))
            kept[situation] = selected
    else:
        for situation in SITUATIONS:
            kept[situation] = [_generate(situation, seed, index) for index in range(PER_SITUATION)]
    cases_dir = out / "cases"
    homes_dir = out / "homes"
    cases_dir.mkdir(parents=True, exist_ok=True)
    homes_dir.mkdir(parents=True, exist_ok=True)
    case_path = cases_dir / "situations_dev.jsonl"
    total = 0
    with case_path.open("w", encoding="utf-8") as handle:
        for situation in SITUATIONS:
            for case, home in kept[situation]:
                case["id"] = f"situations_dev_{total + 1:04d}"
                total += 1
                handle.write(json.dumps(case, ensure_ascii=False) + "\n")
                (homes_dir / f"{home['home_id']}.json").write_text(
                    json.dumps(home, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
    final_counts = {situation: len(kept[situation]) for situation in SITUATIONS}
    if against is not None:
        dropped_report = {situation: dropped.get(situation, 0) for situation in SITUATIONS}
        print(f"dropped: {dropped_report}")
        print(f"final_counts: {final_counts}")
    summary = {
        "seed": seed,
        "cases_written": total,
        "homes_written": total,
        "cases_per_situation": final_counts,
        "dropped": {situation: dropped.get(situation, 0) for situation in SITUATIONS} if against is not None else {},
        "cases_path": str(case_path),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the situations development set.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--against", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = build(args.out, seed=args.seed, against=args.against)
    if args.against is not None and any(count < MIN_AFTER_AGAINST for count in summary["cases_per_situation"].values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())