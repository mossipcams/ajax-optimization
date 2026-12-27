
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
    entity_supports,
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
    _BRANDS,
    _ENTITY_TEMPLATES,
    _HOLDOUT_ROLES,
    _OUTDOOR_AREAS,
    _random_entity_name,
    _real_shape_rename,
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
TYPE_ONLY_FIRST_RATE = 0.3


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


_SHARED_NAME_CAPABILITIES = frozenset(
    {"lights", "fans", "switches", "covers", "locks", "media_players", "climate"}
)
_SHARED_NAME_SKIP_OPS = frozenset(
    {
        ("climate", "set_temperature"),
        ("media_players", "volume_up"),
        ("media_players", "volume_down"),
        ("media_players", "search_and_play"),
    }
)
_SHARED_NAME_LABELS = (
    "Office", "Front Porch", "Reading Corner", "Bay Window", "Fireplace", "Entry",
    "Sunroom", "Mudroom", "Back Porch", "Garden Gate", "Side Entry",
)
_SHARED_NAME_PARTNERS = {
    "lights": ("fans", "switches", "covers", "locks", "media_players", "climate"),
    "fans": ("lights", "switches", "covers"),
    "switches": ("lights", "fans"),
    "covers": ("lights", "locks", "fans"),
    "locks": ("lights", "covers"),
    "media_players": ("lights", "switches", "climate"),
    "climate": ("lights", "media_players", "fans"),
}
_COVER_DEVICE_CLASS_WORDS: dict[str, tuple[str, ...]] = {
    "blind": ("blind", "blinds"),
    "curtain": ("curtain", "curtains"),
    "shade": ("shade", "shades"),
    "garage": ("garage door",),
    "gate": ("gate",),
    "awning": ("awning",),
}
_COVER_NAME_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("blinds", ("blind", "blinds")),
    ("blind", ("blind", "blinds")),
    ("curtains", ("curtain", "curtains")),
    ("curtain", ("curtain", "curtains")),
    ("drapes", ("drape", "drapes")),
    ("shades", ("shade", "shades")),
    ("shade", ("shade", "shades")),
    ("garage door", ("garage door",)),
    (" gate", ("gate",)),
    ("awning", ("awning",)),
)
_SHARED_NAME_LIVING_AREAS = frozenset(
    {
        "Living Room", "Family Room", "Den", "Lounge", "Media Room", "Home Theater",
        "Games Room", "Bonus Room", "Sunroom", "Reading Nook", "Music Room",
    },
)
_SHARED_NAME_ENTRANCE_AREAS = frozenset(
    {
        "Entryway", "Foyer", "Hallway", "Landing", "Mudroom", "Porch", "Staircase",
        "Cloakroom",
    },
)


def type_words(entity: dict[str, Any]) -> tuple[str, ...]:
    capability = entity.get("capability")
    name_cf = entity.get("name", "").casefold()
    device_class = (entity.get("device_class") or "").casefold()
    words: list[str] = []
    if capability == "media_players":
        dc = device_class or "tv"
        if dc == "tv":
            words = ["tv", "television"]
        elif dc == "speaker":
            words = ["speaker"]
        elif dc == "receiver":
            words = ["receiver"]
        else:
            words = [dc]
    elif capability == "covers":
        if device_class in _COVER_DEVICE_CLASS_WORDS:
            words.extend(_COVER_DEVICE_CLASS_WORDS[device_class])
        for hint, hinted in _COVER_NAME_HINTS:
            if hint in name_cf:
                words.extend(hinted)
        if not words:
            words = ["blind", "blinds"]
    elif capability == "climate":
        if re.search(r"\b(?:ac|a/c|air conditioner|air conditioning|mini split|split|ductless)\b", name_cf):
            words = ["ac", "air conditioning", "air conditioner"]
        else:
            heating_words = [
                word
                for word in ("heater", "heating", "furnace", "boiler", "heat pump", "radiator")
                if re.search(rf"\b{re.escape(word)}\b", name_cf)
            ]
            words = heating_words or ["thermostat"]
    elif capability == "switches":
        words = ["outlet", "plug", "switch"]
    elif capability == "locks":
        words = ["lock", "door"] if "gate" not in name_cf else ["lock"]
    elif capability == "lights":
        words = ["light", "lights"]
    elif capability == "fans":
        words = ["fan"]
    elif capability == "vacuums":
        words = ["vacuum", "robot vacuum"]
    elif capability == "lawn_mowers":
        words = ["mower", "lawn mower"]
    holdout_cf = {phrase.casefold() for phrase in _HOLDOUT_ROLES.get(capability or "", ())}
    seen: set[str] = set()
    out: list[str] = []
    for word in words:
        lowered = word.casefold()
        if lowered in holdout_cf:
            continue
        if lowered not in seen:
            seen.add(lowered)
            out.append(word)
    return tuple(out)


def _shared_name_label_fits(label: str, area: str) -> bool:
    outdoor_entrance = area in _OUTDOOR_AREAS or area in _SHARED_NAME_ENTRANCE_AREAS
    living = area in _SHARED_NAME_LIVING_AREAS
    if label == "Office":
        return area == "Office"
    if label in {"Front Porch", "Back Porch", "Garden Gate"}:
        return outdoor_entrance
    if label in {"Reading Corner", "Bay Window", "Fireplace"}:
        return living
    if label in {"Entry", "Side Entry"}:
        return outdoor_entrance
    if label == "Sunroom":
        return area == "Sunroom"
    if label == "Mudroom":
        return area == "Mudroom"
    return False


def _shared_name_candidates(
    home: dict[str, Any],
    target_entity: dict[str, Any],
    capability: str,
    area: str,
    rng: random.Random,
) -> list[str]:
    room_names_cf = {name.casefold() for name in home_areas(home)[0]}
    taken = {entity["name"].casefold() for entity in home["entities"]}
    area_cf = area.casefold()
    others_same_cap = [
        entity
        for entity in home["entities"]
        if entity["area"] == area
        and entity["capability"] == capability
        and entity is not target_entity
        and not is_satellite(entity)
    ]
    candidates: list[str] = []
    if not others_same_cap and area_cf not in taken and rng.random() < 0.5:
        candidates.append(area)
    for label in _SHARED_NAME_LABELS:
        if not _shared_name_label_fits(label, area):
            continue
        label_cf = label.casefold()
        if label_cf in taken:
            continue
        if label_cf in room_names_cf and label_cf != area_cf:
            continue
        candidates.append(label)
    rng.shuffle(candidates)
    return candidates


def _partner_aliases_safe(partner: dict[str, Any], target_entity: dict[str, Any]) -> None:
    capability = target_entity.get("capability") or ""
    target_words = {w.casefold() for w in type_words(target_entity)}
    for part in list(target_words):
        for token in part.split():
            target_words.add(token)
    if capability in _ENTITY_TEMPLATES:
        target_words.add(_ENTITY_TEMPLATES[capability][0].casefold())
    partner["aliases"] = [
        alias
        for alias in partner.get("aliases", [])
        if not any(word in alias.casefold() for word in target_words if word)
    ]


def _shared_name_spoken(
    shared_name: str,
    target_entity: dict[str, Any],
    operation: str,
    rng: random.Random,
) -> str | None:
    capability = target_entity.get("capability")
    spoken_words = type_words(target_entity)
    lowered = shared_name.casefold()
    if capability == "locks" and operation in {"lock", "unlock"}:
        head = shared_name.split()[0]
        return lowered if re.search(r"['’]s?$", head) else f"the {lowered}"
    if not spoken_words:
        return None
    type_word = rng.choice(spoken_words)
    return f"the {lowered} {type_word}"


_TYPE_ONLY_CAPABILITIES = frozenset(
    {"lights", "fans", "switches", "covers", "locks", "media_players", "climate", "vacuums", "lawn_mowers"}
)
def _type_only_words(entity: dict[str, Any], capability: str, operation: str) -> list[str]:
    words = list(type_words(entity))
    if capability == "locks" and operation not in {"lock", "unlock"}:
        words = [word for word in words if word != "door"]
    if capability == "lights":
        words = [word for word in words if word != "lights"]
    return words


def _type_only_rename(
    home: dict[str, Any], entity: dict[str, Any], capability: str, word: str, rng: random.Random,
) -> None:
    if any(re.search(rf"\b{re.escape(token)}\b", entity["name"].casefold()) for token in word.split()) and rng.random() < 0.6:
        brands = list(_BRANDS.get(capability, ()))
        rng.shuffle(brands)
        taken = {name.casefold() for other in home["entities"] for name in names_of(other)}
        for brand in brands:
            candidate = f"{brand} {entity['area']}"
            if (
                candidate.casefold() not in taken
                and candidate.casefold() not in _reserved_names()
                and word in type_words({**entity, "name": candidate})
            ):
                _real_shape_rename(entity, candidate)
                break


def _type_only(
    home: dict[str, Any],
    target_entity: dict[str, Any],
    capability: str,
    operation: str,
    index: int,
    seed: int,
    rate: float,
    cap_entities: list[dict[str, Any]],
) -> str | None:
    if (capability, operation) == ("vacuums", "clean_area"):
        return None
    if rate <= 0.0 or capability not in _TYPE_ONLY_CAPABILITIES or is_satellite(target_entity):
        return None
    op_spec = operation_spec(capability, operation)
    if op_spec is None:
        return None
    if op_spec.support not in (SupportLevel.SUPPORTED, SupportLevel.PARTIAL) or not op_spec.tool_name:
        return None
    if not entity_supports(target_entity, capability, operation):
        return None
    rng = random.Random(zlib.crc32(f"type-only:{index}:{seed}".encode()))
    if rng.random() >= rate:
        return None
    words = _type_only_words(target_entity, capability, operation)
    if not words:
        return None
    word = rng.choice(words)
    phrase = f"the {word}"
    remaining = [
        entity
        for entity in home["entities"]
        if entity is target_entity or entity["domain"] != target_entity["domain"] or is_satellite(entity)
    ]
    if names_other_device(remaining, target_entity, phrase):
        return None
    _type_only_rename(home, target_entity, capability, word, rng)
    home["entities"][:] = remaining
    cap_entities[:] = [entity for entity in cap_entities if entity is target_entity]
    return phrase


def _type_only_ask(
    home: dict[str, Any],
    target_entity: dict[str, Any],
    capability: str,
    operation: str,
    index: int,
    seed: int,
    rate: float,
    cap_entities: list[dict[str, Any]],
) -> tuple[str, list[str]] | None:
    if (capability, operation) == ("vacuums", "clean_area"):
        return None
    if rate <= 0.0 or capability not in _TYPE_ONLY_CAPABILITIES or is_satellite(target_entity):
        return None
    op_spec = operation_spec(capability, operation)
    if op_spec is None:
        return None
    if op_spec.support not in (SupportLevel.SUPPORTED, SupportLevel.PARTIAL) or not op_spec.tool_name:
        return None
    if not entity_supports(target_entity, capability, operation):
        return None
    rng = random.Random(zlib.crc32(f"type-only-ask:{index}:{seed}".encode()))
    if rng.random() >= rate:
        return None
    target_words = _type_only_words(target_entity, capability, operation)
    if not target_words:
        return None
    satellite_area = (home.get("sayso_entity_area") or "").casefold()
    if (target_entity.get("area") or "").casefold() == satellite_area:
        return None
    partners = [
        entity
        for entity in home["entities"]
        if entity is not target_entity
        and entity["domain"] == target_entity["domain"]
        and not is_satellite(entity)
        and entity_supports(entity, capability, operation)
        and (entity.get("area") or "").casefold() != satellite_area
        and (entity.get("area") or "").casefold() != (target_entity.get("area") or "").casefold()
    ]
    rng.shuffle(partners)
    other = None
    shared: list[str] = []
    for partner in partners:
        candidate_words = [word for word in target_words if word in _type_only_words(partner, capability, operation)]
        if candidate_words:
            other, shared = partner, candidate_words
            break
    if other is None:
        areas, floors = home_areas(home)
        available = [
            area for area in areas
            if area.casefold() != satellite_area and area.casefold() != (target_entity.get("area") or "").casefold()
        ]
        rng.shuffle(available)
        owners = tuple(home.get("owners") or ())
        for area in available:
            for _attempt in range(6):
                taken = {e["entity_id"].split(".", 1)[1] for e in home["entities"]}
                name = _random_entity_name(
                    capability, area, len(home["entities"]), index, rng, taken=taken,
                    **({"owners": owners} if owners else {}),
                )
                if is_satellite_name(name) or name.casefold() == target_entity["name"].casefold():
                    continue
                injected = make_entity(
                    name=name, capability=capability, area=area,
                    floor=floors.get(area, "Main Floor"), rng=rng,
                )
                candidate_words = [
                    word for word in target_words if word in _type_only_words(injected, capability, operation)
                ]
                if candidate_words and entity_supports(injected, capability, operation):
                    other, shared = injected, candidate_words
                    break
            if other is not None:
                break
    if other is None or not shared:
        return None
    word = rng.choice(shared)
    phrase = f"the {word}"
    pool = list(home["entities"])
    if other not in pool:
        pool.append(other)
    remaining = [
        entity
        for entity in pool
        if entity is target_entity or entity is other or entity["domain"] != target_entity["domain"] or is_satellite(entity)
    ]
    if names_other_device([target_entity, other], target_entity, phrase) or names_other_device([target_entity, other], other, phrase):
        return None
    home["entities"][:] = remaining
    cap_entities[:] = [entity for entity in (target_entity, other) if entity in home["entities"]]
    _type_only_rename(home, target_entity, capability, word, rng)
    _type_only_rename(home, other, capability, word, rng)
    candidates = [target_entity["name"], other["name"]]
    if candidates[0].casefold() == candidates[1].casefold():
        return None
    rng.shuffle(candidates)
    return phrase, candidates


def _shared_name_disambig(
    home: dict[str, Any],
    target_entity: dict[str, Any],
    capability: str,
    operation: str,
    index: int,
    seed: int,
    rate: float,
) -> str | None:
    if rate <= 0.0:
        return None
    if capability not in _SHARED_NAME_CAPABILITIES or (capability, operation) in _SHARED_NAME_SKIP_OPS:
        return None
    if is_satellite(target_entity):
        return None
    rng = random.Random(zlib.crc32(f"shared-name:{index}:{seed}".encode()))
    if rng.random() >= rate:
        return None
    area = target_entity["area"]
    partners = list(_SHARED_NAME_PARTNERS.get(capability, ()))
    rng.shuffle(partners)
    labels = _shared_name_candidates(home, target_entity, capability, area, rng)
    if not labels or not partners:
        return None
    floors = home_areas(home)[1]
    floor = floors.get(area, "Main Floor")
    owners = tuple(home.get("owners") or ())
    twin: dict[str, Any] | None = None
    for shared_name in labels:
        twin = None
        for partner_cap in partners:
            in_room = [
                entity
                for entity in home["entities"]
                if entity is not target_entity
                and entity["capability"] == partner_cap
                and entity["area"] == area
                and not is_satellite(entity)
            ]
            inject_rng = random.Random(
                zlib.crc32(f"shared-name-inject:{index}:{seed}:{partner_cap}:{shared_name}".encode())
            )
            if inject_rng.random() < 0.65 or not in_room:
                slug_taken = {e["entity_id"].split(".", 1)[1] for e in home["entities"]}
                temp = _random_entity_name(
                    partner_cap, area, len(home["entities"]), index, rng,
                    taken=slug_taken, **({"owners": owners} if owners else {}),
                )
                if is_satellite_name(temp):
                    continue
                needed = set(_ENTITY_TEMPLATES[partner_cap][2])
                twin = make_entity(
                    name=temp,
                    capability=partner_cap,
                    area=area,
                    floor=floor,
                    rng=rng,
                    features=tuple(sorted(needed)),
                    aliases=[],
                )
                break
            twin = rng.choice(in_room)
            break
        if twin is None:
            continue
        spoken_rng = random.Random(
            zlib.crc32(f"shared-name-phrase:{index}:{seed}:{shared_name}".encode())
        )
        spoken_words = type_words(target_entity)
        phrase = _shared_name_spoken(shared_name, target_entity, operation, spoken_rng)
        if phrase is None:
            continue
        if names_other_device(home["entities"], target_entity, phrase):
            continue
        if operation in {"turn_on", "turn_off"} and not any(
            word in phrase.casefold() for word in spoken_words
        ):
            continue
        idx = home["entities"].index(target_entity)
        if twin in home["entities"]:
            home["entities"].remove(twin)
        home["entities"].remove(target_entity)
        home["entities"].insert(idx, twin)
        home["entities"].insert(idx + 1, target_entity)
        _real_shape_rename(twin, shared_name)
        _real_shape_rename(target_entity, shared_name)
        _partner_aliases_safe(twin, target_entity)
        remove_canonical_alias_collisions(home["entities"])
        return phrase
    return None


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
    shared_name_rate: float = 0.0,
    type_only_rate: float = 0.0,
    type_only_ask_rate: float = 0.0,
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
    type_only_first = False
    if capability in {"fans", "switches"} and type_only_rate > 0.0:
        type_only_first = random.Random(zlib.crc32(f"type-only-first:{index}:{seed}".encode())).random() < TYPE_ONLY_FIRST_RATE
    generic = None
    shared_word = None
    if not type_only_first and generated_home and robustness == "ordinary" and family in {None, "ordinary", "settings"} and cap_entities:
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
        not type_only_first
        and generated_home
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
    shared_name_phrase = None
    if (
        not type_only_first
        and generated_home
        and robustness == "ordinary"
        and family in {None, "ordinary"}
        and targeting == "individual"
        and generic is None
        and shared_word is None
        and spoken_as_light is None
        and appliance is None
        and target_entity is not None
    ):
        shared_name_phrase = _shared_name_disambig(
            home, target_entity, capability, operation, index, seed, shared_name_rate,
        )
    type_only_phrase = None
    type_only_ask = None
    type_only_eligible = (
        generated_home
        and robustness == "ordinary"
        and family in {None, "ordinary"}
        and targeting == "individual"
        and generic is None
        and shared_word is None
        and spoken_as_light is None
        and appliance is None
        and shared_name_phrase is None
        and target_entity is not None
    )
    if type_only_eligible and type_only_ask_rate > 0.0:
        type_only_ask = _type_only_ask(
            home, target_entity, capability, operation, index, seed, type_only_ask_rate, cap_entities,
        )
    if type_only_ask is None and type_only_eligible:
        type_only_phrase = _type_only(
            home, target_entity, capability, operation, index, seed, type_only_rate, cap_entities,
        )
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
    if shared_name_phrase is not None and target_entity is not None:
        scenario["spoken_targets"] = {target_entity["name"]: shared_name_phrase}
    if type_only_phrase is not None and target_entity is not None:
        scenario["spoken_targets"] = {target_entity["name"]: type_only_phrase}
    if type_only_ask is not None and target_entity is not None:
        scenario["spoken_targets"] = {name: type_only_ask[0] for name in type_only_ask[1]}
        scenario["type_only_ask"] = True
        scenario["type_only_candidates"] = list(type_only_ask[1])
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
    if type_only_ask is not None and "variant_tag" not in scenario:
        scenario["variant_tag"] = "type_only_ask"
    elif type_only_phrase is not None and "variant_tag" not in scenario:
        scenario["variant_tag"] = "type_only"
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
