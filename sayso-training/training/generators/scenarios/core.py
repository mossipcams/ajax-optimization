
from __future__ import annotations

import hashlib
import json
import random
import re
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
from generators.gold import expected_action, gold_from_scenario, names_of, target_names_from_expected
from generators.correction import entity_name_contains_area
from generators.tools import EXTENDED_LIGHT_COLOURS, namespaced_tool_name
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
    pair_rng = random.Random(zlib.crc32(f"timer-pair:{index}:{seed}".encode()))
    return pair_rng.random() < _TIMER_PAIR_RATE


_GENERIC_CONTRAST_OPERATIONS = frozenset({"turn_on", "turn_off"})
_GENERIC_CONTRAST_CAPABILITIES = frozenset({"lights", "media_players"})
_GENERIC_CONTRAST_NOUNS = {"lights": ("light",), "fans": ("fan",)}
_GENERIC_EXTENDED_OPERATIONS = {
    "fans": frozenset({"turn_on", "turn_off", "set_speed"}),
    "lights": frozenset({"set_brightness", "set_color", "set_color_temperature"}),
    "media_players": frozenset({"volume_set", "volume_up", "volume_down"}),
}
_GENERIC_AREA_FIRST_RATE = 0.6


def _is_generic_noun_extended(capability: str, operation: str) -> bool:
    return operation in _GENERIC_EXTENDED_OPERATIONS.get(capability, frozenset())


def _colour_vocab_extended_colour(
    capability: str, operation: str, index: int, seed: int, extended_rate: float,
) -> str | None:
    if capability != "lights" or operation != "set_color" or extended_rate <= 0.0:
        return None
    gate_rng = random.Random(zlib.crc32(f"colour-vocab-extended:{index}:{seed}".encode()))
    if gate_rng.random() >= extended_rate:
        return None
    return gate_rng.choice(EXTENDED_LIGHT_COLOURS)


def _set_expected_light_colour(expected: dict[str, Any], colour: str) -> bool:
    changed = False
    for call in expected.get("calls") or []:
        arguments = call.get("arguments")
        if call.get("name") == "HassLightSet" and isinstance(arguments, dict) and "color" in arguments:
            arguments["color"] = colour
            changed = True
    return changed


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
    index: int, seed: int, extended_rate: float = 0.0,
) -> tuple[dict[str, Any], str] | None:
    extended = _is_generic_noun_extended(capability, operation)
    if extended:
        if extended_rate <= 0.0:
            return None
        gate_rng = random.Random(zlib.crc32(f"generic-noun-extended:{index}:{seed}".encode()))
        if gate_rng.random() >= extended_rate:
            return None
    elif capability not in _GENERIC_CONTRAST_CAPABILITIES or operation not in _GENERIC_CONTRAST_OPERATIONS:
        return None
    rng = random.Random(zlib.crc32(f"generic-contrast:{index}:{seed}".encode()))
    if not extended and rng.random() >= GENERIC_CONTRAST_RATE:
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


_APPLIANCE_PLUG_NOUNS = (
    "air fryer", "aquarium", "blender", "bread maker", "bread machine", "coffee maker",
    "coffee machine", "dishwasher", "fish tank", "fountain", "fridge", "heater", "juicer",
    "kettle", "microwave", "mixer", "rice cooker", "slow cooker", "toaster",
)

_APPLIANCE_PLUG_INJECT_NAMES = (
    ("Kettle Plug", ("kettle",)),
    ("Coffee Maker Plug", ("coffee maker", "coffee machine")),
    ("Toaster Plug", ("toaster",)),
    ("Air Fryer Plug", ("air fryer",)),
    ("Blender Plug", ("blender",)),
    ("Juicer Plug", ("juicer",)),
    ("Rice Cooker Plug", ("rice cooker",)),
    ("Slow Cooker Plug", ("slow cooker",)),
    ("Aquarium Plug", ("aquarium",)),
    ("Fountain Plug", ("fountain",)),
)

_APPLIANCE_PLUG_HEAVY_NAMES = frozenset({"Kettle Plug", "Coffee Maker Plug"})
_APPLIANCE_PLUG_HEAVY_COPIES = 4


def _appliance_plug_phrase_unique(
    entities: list[dict[str, Any]], target: dict[str, Any], noun: str
) -> bool:
    words = set(noun.split())
    for other in entities:
        if other["name"] == target["name"]:
            continue
        for text in (other["name"], *(other.get("aliases") or [])):
            if words & set(str(text).casefold().split()):
                return False
    return True


def _appliance_plug_phrase(target: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    for alias in target.get("aliases") or []:
        lowered = str(alias).casefold()
        if lowered in _APPLIANCE_PLUG_NOUNS and lowered not in candidates:
            candidates.append(lowered)
    name_lowered = str(target["name"]).casefold()
    for noun in _APPLIANCE_PLUG_NOUNS:
        if (
            name_lowered.endswith(f" {noun} plug")
            or name_lowered.endswith(f" {noun} outlet")
        ) and noun not in candidates:
            candidates.append(noun)
    return candidates


def _inject_appliance_plug(
    home: dict[str, Any], cap_entities: list[dict[str, Any]], index: int, rng: random.Random,
) -> tuple[dict[str, Any], str] | None:
    area = home["sayso_entity_area"]
    floor = home_areas(home)[1].get(area, "Main Floor")
    taken_slugs = {e["entity_id"].split(".", 1)[1] for e in home["entities"]}
    taken_names = {name.casefold() for entity in home["entities"] for name in names_of(entity)}
    reserved = _reserved_names()
    choices = [
        entry
        for entry in _APPLIANCE_PLUG_INJECT_NAMES
        for _ in range(_APPLIANCE_PLUG_HEAVY_COPIES if entry[0] in _APPLIANCE_PLUG_HEAVY_NAMES else 1)
    ]
    rng.shuffle(choices)
    for base, nouns in choices:
        noun = rng.choice(nouns)
        name = f"{area} {base}" if rng.random() < 0.5 else base
        lowered = name.casefold()
        if lowered in reserved or lowered in taken_names or _slug(name) in taken_slugs:
            continue
        if is_satellite_name(name):
            continue
        entity = make_entity(
            name=name,
            capability="switches",
            area=area,
            floor=floor,
            rng=rng,
            aliases=list(nouns),
            features=_ENTITY_TEMPLATES["switches"][2],
        )
        if not _appliance_plug_phrase_unique(home["entities"], entity, noun):
            continue
        if names_other_device(home["entities"], entity, f"the {noun}"):
            continue
        home["entities"].append(entity)
        cap_entities.append(entity)
        return entity, f"the {noun}"
    return None


def _appliance_plug_spoken_target(
    home: dict[str, Any],
    cap_entities: list[dict[str, Any]],
    capability: str,
    index: int,
    seed: int,
    rate: float,
) -> tuple[dict[str, Any], str] | None:
    if rate <= 0.0 or capability != "switches" or not cap_entities:
        return None
    rng = random.Random(zlib.crc32(f"appliance-plug:{index}:{seed}".encode()))
    if rng.random() >= rate:
        return None
    options: list[tuple[dict[str, Any], str]] = []
    for entity in cap_entities:
        for noun in _appliance_plug_phrase(entity):
            phrase = f"the {noun}"
            if _appliance_plug_phrase_unique(home["entities"], entity, noun):
                options.append((entity, phrase))
    if not options:
        return _inject_appliance_plug(home, cap_entities, index, rng)
    rng.shuffle(options)
    return options[0]


def _shared_word_disambig_target(
    home: dict[str, Any],
    cap_entities: list[dict[str, Any]],
    capability: str,
    operation: str,
    index: int,
    seed: int,
    rate: float,
) -> tuple[dict[str, Any], str] | None:
    if rate <= 0.0:
        return None
    rng = random.Random(zlib.crc32(f"shared-word-disambig:{index}:{seed}".encode()))
    if rng.random() >= rate:
        return None
    area = home["sayso_entity_area"]
    domain = CAPABILITIES[capability].domain
    owner_words = {
        token
        for owner in home.get("owners") or ()
        for token in owner.casefold().split()
    }
    words_by_entity = {
        id(entity): {
            word
            for text in [entity["name"], *entity.get("aliases", [])]
            for word in text.casefold().split()
            if len(word) > 2
        }
        for entity in home["entities"]
    }
    in_area = [
        entity
        for entity in cap_entities
        if entity["area"] == area
        and not is_satellite(entity)
        and entities_supporting([entity], capability, operation)
    ]
    candidates: list[tuple[dict[str, Any], list[str], list[str]]] = []
    for entity in in_area:
        own = words_by_entity[id(entity)]
        others = [other for other in home["entities"] if other is not entity]
        shared = any(
            other["area"] == area
            and other["domain"] == domain
            and own & words_by_entity[id(other)]
            for other in others
        )
        if not shared:
            continue
        other_words = set().union(*(words_by_entity[id(other)] for other in others))
        distinguishing = [
            word for word in sorted(own - other_words) if word not in owner_words
        ]
        alias_options = [
            alias
            for alias in _usable_aliases(entity, home)
            if {w for w in alias.casefold().split() if len(w) > 2}
            and not ({w for w in alias.casefold().split() if len(w) > 2} & other_words)
        ]
        if distinguishing or alias_options:
            candidates.append((entity, distinguishing, alias_options))
    if not candidates:
        return None
    entity, distinguishing, alias_options = rng.choice(candidates)
    if alias_options and rng.random() < 0.5:
        return entity, rng.choice(alias_options)
    if distinguishing:
        return entity, f"the {rng.choice(distinguishing)} {_plural(domain)}"
    return entity, rng.choice(alias_options)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[\w'’]+", text.casefold()))


def _short_lock_phrase(home: dict[str, Any], lock: dict[str, Any], operation: str) -> str | None:
    head, _, tail = lock["name"].rpartition(" ")
    if tail.casefold() != "lock" or not head:
        return None
    words = _words(head)
    if operation == "unlock" and not ("door" in words and _words(lock["area"]) <= words):
        return None
    if any(words <= _words(area) for area in home_areas(home)[0]):
        return None
    if any(
        words <= _words(f"{name} {entity['area']}")
        for entity in home["entities"] if entity is not lock
        for name in names_of(entity)
    ):
        return None
    return head if re.search(r"['’]s?$", head.split()[0]) else f"the {head}"


def _lock_light_pair(
    home: dict[str, Any], light: dict[str, Any], index: int, seed: int, rate: float,
) -> list[tuple[dict[str, Any], str]] | None:
    if rate <= 0.0:
        return None
    rng = random.Random(zlib.crc32(f"lock-light-pair:{index}:{seed}".encode()))
    if rng.random() >= rate:
        return None
    locks = [entity for entity in home["entities"] if entity["capability"] == "locks"]
    if not locks:
        return None
    pair = [
        (rng.choice(locks), rng.choice(("lock", "unlock"))),
        (light, rng.choice(("turn_on", "turn_off"))),
    ]
    rng.shuffle(pair)
    return pair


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
    real_shape_rate: float = 0.0,
    switch_spoken_as_light_rate: float = 0.0,
    shared_word_disambig_rate: float = 0.0,
    appliance_plug_rate: float = 0.0,
    generic_noun_extended_rate: float = 0.0,
    colour_vocab_extended_rate: float = 0.0,
    lamp_alias_lamps_only: bool = False,
    lock_light_pair_rate: float = 0.0,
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
        home = generate_home(
            index, home_size, rng, bare_name_rate=bare_name_rate, real_shape_rate=real_shape_rate,
            lamp_alias_lamps_only=lamp_alias_lamps_only,
        )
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
    shared_word = None
    if generated_home and robustness == "ordinary" and family in {None, "ordinary", "settings"} and cap_entities:
        generic = _generic_contrast_target(
            home, cap_entities, capability, operation, index, seed, generic_noun_extended_rate
        )
        if generic is None and targeting == "individual":
            shared_word = _shared_word_disambig_target(
                home, cap_entities, capability, operation, index, seed, shared_word_disambig_rate
            )
    spoken_as_light = None
    if spoken_steer and generic is None and shared_word is None:
        spoken_as_light = _switch_spoken_as_light(home, cap_entities, index, seed)
    appliance = None
    if (
        generated_home
        and robustness in {"ordinary", "multi_action"}
        and family in {None, "ordinary"}
    ):
        appliance = _appliance_plug_spoken_target(
            home, cap_entities, capability, index, seed, appliance_plug_rate
        )
    if appliance is not None and robustness == "ordinary":
        targeting = "individual"
    if generic is not None:
        target_entity = generic[0]
    elif shared_word is not None:
        target_entity = shared_word[0]
    elif spoken_as_light is not None:
        target_entity = spoken_as_light[0]
    elif appliance is not None:
        target_entity = appliance[0]
    else:
        target_entity = pick_target(cap_entities, index, target_usage) if cap_entities else None
    lock_light = None
    if (
        robustness == "multi_action"
        and capability == "lights"
        and operation in {"turn_on", "turn_off"}
        and len(cap_entities) >= 2
    ):
        lock_light = _lock_light_pair(home, target_entity, index, seed, lock_light_pair_rate)
    if lock_light:
        operation = next(op for entity, op in lock_light if entity is target_entity)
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
        if _is_generic_noun_extended(capability, operation):
            scenario["variant_tag"] = "generic_noun_v2"
    if shared_word is not None:
        scenario["spoken_targets"] = {shared_word[0]["name"]: shared_word[1]}
    if spoken_as_light is not None:
        scenario["spoken_targets"] = {spoken_as_light[0]["name"]: spoken_as_light[1]}
    if appliance is not None:
        scenario["spoken_targets"] = {appliance[0]["name"]: appliance[1]}
        if target_entity is appliance[0]:
            scenario["variant_tag"] = "appliance_v7"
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
    if lock_light:
        scenario["target_entities"] = [entity for entity, _ in lock_light]
        scenario["targeting"] = "multiple"
    elif robustness == "multi_action" and len(cap_entities) >= 2:
        if _is_timer_pair(index, seed):
            scenario["target_entities"] = [target_entity]
            scenario["timer_companion"] = True
        else:
            others = [e for e in home["entities"]
                      if capability != "scripts" and e["capability"] != capability
                      and trainable_operations(CAPABILITIES[e["capability"]])]
            scenario["target_entities"] = [target_entity, rng.choice(others)] if others else cap_entities[:2]
        scenario["targeting"] = "multiple"
    if lock_light:
        scenario["expected"] = {
            "kind": "action",
            "calls": [call for entity, op in lock_light for call in expected_action(entity, op, rng)["calls"]],
        }
    else:
        scenario["expected"] = gold_from_scenario(scenario, rng)
    colour = _colour_vocab_extended_colour(capability, operation, index, seed, colour_vocab_extended_rate)
    if colour is not None and _set_expected_light_colour(scenario["expected"], colour):
        scenario["variant_tag"] = "colour_v3"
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
    if lock_light:
        lock, lock_operation = next(item for item in lock_light if item[0] is not target_entity)
        phrase = _short_lock_phrase(home, lock, lock_operation)
        if phrase:
            scenario["spoken_targets"] = {**scenario.get("spoken_targets", {}), lock["name"]: phrase}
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
