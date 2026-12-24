#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import jsonschema
import yaml

TRAINING_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from generators.homes import CAPABILITIES, make_entity

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_SCHEMA_PATH = REPO_ROOT / "vendor" / "SaySo" / "schemas" / "ha-2026.11.1-tools.json"
SOURCE = "OHF-Voice/intents tests/en"
LICENSE = "CC-BY-4.0"
BLOCKED_INTENT_PREFIXES = ("HassShoppingList", "HassList", "HassLawnMower")
DOMAIN_NAMESPACES = frozenset({"light", "media_player", "fan", "climate", "vacuum", "cover"})
SHARED_HOME_ID = "intents_dev_fixtures"
SEED = 20261021


def _load_tools(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text())
    tools: dict[str, dict[str, Any]] = {}
    for entry in data["tools"]:
        function = entry["function"]
        prefix, _, intent = function["name"].partition("__")
        tools[intent] = {"name": function["name"], "domain": prefix, "parameters": function["parameters"]}
    return tools


def _domain_capabilities() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for spec in CAPABILITIES.values():
        mapping.setdefault(spec.domain, spec.name)
    return mapping


def _revision(intents_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(intents_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _entity_domain(source: dict[str, Any]) -> str:
    return source.get("domain") or str(source.get("id") or source.get("entity_id") or "").partition(".")[0]


def _source_id(source: dict[str, Any]) -> str | None:
    return source.get("id") or source.get("entity_id")


def _count_unmapped(sources: list[dict[str, Any]], domain_capabilities: dict[str, str], counter: Counter) -> None:
    for source in sources:
        domain = _entity_domain(source)
        if domain not in domain_capabilities:
            counter[domain] += 1


def _overridden(source: dict[str, Any], own_entities: list[dict[str, Any]]) -> bool:
    source_id = _source_id(source)
    return any(
        own.get("name") == source.get("name") or (source_id and source_id == _source_id(own))
        for own in own_entities
    )


def _home_names(home: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for entity in home["entities"]:
        names.add(entity["name"].casefold())
        names.update(alias.casefold() for alias in entity["aliases"])
    return names


def _targets_home(intent: str, arguments: dict[str, Any], names: set[str]) -> bool:
    if "Timer" in intent or "name" not in arguments:
        return True
    return str(arguments["name"]).casefold() in names


def _load_fixtures(path: Path) -> tuple[dict[str, dict[str, str]], list[dict[str, Any]]]:
    data = yaml.safe_load(path.read_text()) or {}
    floors = {floor["id"]: floor["name"] for floor in data.get("floors") or []}
    areas = {
        area["id"]: {"name": area["name"], "floor": floors.get(area.get("floor"), "Main Floor")}
        for area in data.get("areas") or []
    }
    return areas, list(data.get("entities") or [])


def _area_names(entries: Any) -> list[str]:
    names = []
    for entry in entries or []:
        if isinstance(entry, dict):
            name = entry.get("name")
        else:
            name = entry
        if name and name not in names:
            names.append(name)
    return names


def _build_entities(
    sources: list[dict[str, Any]],
    area_names: list[str],
    fixture_areas: dict[str, dict[str, str]],
    fallback_area: tuple[str, str] | None,
    domain_capabilities: dict[str, str],
    rng: random.Random,
    drops: Counter,
) -> list[dict[str, Any]]:
    entities = []
    for source in sources:
        capability = domain_capabilities.get(_entity_domain(source))
        if capability is None:
            continue
        source_area = source.get("area")
        if isinstance(source_area, str) and source_area in fixture_areas:
            area = fixture_areas[source_area]["name"]
            floor = fixture_areas[source_area]["floor"]
        elif isinstance(source_area, str) and source_area:
            area = source_area
            floor = "Main Floor"
        elif area_names:
            area = area_names[0]
            floor = "Main Floor"
        elif fallback_area is not None:
            area, floor = fallback_area
        else:
            drops["unplaced_entity"] += 1
            continue
        entity = make_entity(
            name=source["name"],
            capability=capability,
            area=area,
            floor=floor,
            rng=rng,
            state=source.get("state"),
        )
        source_id = _source_id(source)
        if source_id:
            entity["entity_id"] = source_id
        entities.append(entity)
    return entities


def _build_home(
    home_id: str,
    area_names: list[str],
    entity_sources: list[dict[str, Any]],
    fixture_areas: dict[str, dict[str, str]],
    fallback_area: tuple[str, str] | None,
    domain_capabilities: dict[str, str],
    rng: random.Random,
    drops: Counter,
) -> dict[str, Any]:
    entities = _build_entities(
        entity_sources, area_names, fixture_areas, fallback_area, domain_capabilities, rng, drops,
    )
    entity_areas = list(dict.fromkeys(entity["area"] for entity in entities))
    area_order = list(dict.fromkeys([*area_names, *entity_areas]))
    satellite_area = area_order[0] if area_order else "Kitchen"
    areas = {name: [] for name in area_order} or {satellite_area: []}
    return {
        "home_id": home_id,
        "satellite_area": satellite_area,
        "sayso_entity_area": satellite_area,
        "areas": areas,
        "area_aliases": {name: [] for name in areas},
        "entities": entities,
    }


def _block_intent(block: dict[str, Any], directory: str) -> str:
    intent = block.get("intent")
    if isinstance(intent, dict) and intent.get("name"):
        return str(intent["name"])
    return directory


def _block_slots(block: dict[str, Any]) -> dict[str, Any]:
    slots = block.get("slots")
    if isinstance(slots, dict):
        return slots
    intent = block.get("intent")
    if isinstance(intent, dict) and isinstance(intent.get("slots"), dict):
        return intent["slots"]
    return {}


def _arguments(slots: dict[str, Any], parameters: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    properties = parameters.get("properties") or {}
    arguments: dict[str, Any] = {}
    for key, value in slots.items():
        property_schema = properties.get(key)
        if property_schema is None:
            return None, key
        if property_schema.get("type") == "array" and isinstance(value, str):
            value = [value]
        arguments[key] = value
    return arguments, None


def _validates(arguments: dict[str, Any], parameters: dict[str, Any]) -> bool:
    try:
        jsonschema.validate(arguments, parameters)
    except jsonschema.ValidationError:
        return False
    return True


def _with_implied_domain(arguments: dict[str, Any], namespace: str) -> bool:
    if namespace not in DOMAIN_NAMESPACES or "name" in arguments or "domain" in arguments:
        return False
    if "area" not in arguments and "floor" not in arguments:
        return False
    arguments["domain"] = [namespace]
    return True


def _needs_device_context(intent: str, arguments: dict[str, Any]) -> bool:
    if "Timer" in intent or intent == "HassBroadcast":
        return False
    return not ({"name", "area", "floor"} & arguments.keys())


def build(intents_root: Path, out_dir: Path) -> dict[str, Any]:
    tests_dir = intents_root / "tests" / "en"
    tools = _load_tools(TOOL_SCHEMA_PATH)
    domain_capabilities = _domain_capabilities()
    fixture_areas, fixture_entities = _load_fixtures(tests_dir / "_fixtures.yaml")
    revision = _revision(intents_root)
    rng = random.Random(SEED)
    drops: Counter = Counter()
    per_intent: Counter = Counter()
    implied_domain_calls = 0
    unmapped_domains: Counter = Counter()
    fixture_area_list = list(fixture_areas.values())
    fixture_area_names = _area_names(fixture_area_list)
    fallback_area = (fixture_area_list[0]["name"], fixture_area_list[0]["floor"]) if fixture_area_list else None
    _count_unmapped(fixture_entities, domain_capabilities, unmapped_domains)

    homes: dict[str, dict[str, Any]] = {
        SHARED_HOME_ID: _build_home(
            SHARED_HOME_ID, fixture_area_names, fixture_entities,
            fixture_areas, None, domain_capabilities, rng, drops,
        )
    }
    names_by_home: dict[str, set[str]] = {SHARED_HOME_ID: _home_names(homes[SHARED_HOME_ID])}

    cases: list[dict[str, Any]] = []
    sentences_read = 0
    for path in sorted(tests_dir.glob("*/*.yaml")):
        data = yaml.safe_load(path.read_text()) or {}
        directory = path.parent.name
        own_entities = list(data.get("entities") or [])
        home_id = SHARED_HOME_ID
        if own_entities:
            home_id = f"intents_dev_{directory}_{path.stem}"
            _count_unmapped(own_entities, domain_capabilities, unmapped_domains)
            entity_sources = [e for e in fixture_entities if not _overridden(e, own_entities)] + own_entities
            area_names = list(dict.fromkeys([*fixture_area_names, *_area_names(data.get("areas"))]))
            homes[home_id] = _build_home(
                home_id, area_names, entity_sources,
                fixture_areas, fallback_area, domain_capabilities, rng, drops,
            )
            names_by_home[home_id] = _home_names(homes[home_id])
        for block_index, block in enumerate(data.get("tests") or []):
            intent = _block_intent(block, directory)
            slots = _block_slots(block)
            for sentence in block.get("sentences") or []:
                sentences_read += 1
                if "context" in block:
                    drops["context"] += 1
                    continue
                if intent.startswith(BLOCKED_INTENT_PREFIXES):
                    drops["blocked_intent_prefix"] += 1
                    continue
                tool = tools.get(intent)
                if tool is None:
                    drops["no_tool"] += 1
                    continue
                arguments, unmapped = _arguments(slots, tool["parameters"])
                if arguments is None or unmapped is not None:
                    drops["unmapped_slot"] += 1
                    continue
                gained_domain = _with_implied_domain(arguments, tool["domain"])
                if not _validates(arguments, tool["parameters"]):
                    drops["invalid_arguments"] += 1
                    continue
                if _needs_device_context(intent, arguments):
                    drops["needs_device_context"] += 1
                    continue
                if not _targets_home(intent, arguments, names_by_home[home_id]):
                    drops["target_not_in_home"] += 1
                    continue
                implied_domain_calls += gained_domain
                cases.append({
                    "id": f"intents_dev_{len(cases) + 1:04d}",
                    "category": intent,
                    "tags": ["intents_dev"],
                    "household": home_id,
                    "utterance": sentence,
                    "unavailable": None,
                    "expected": {
                        "response_type": "action",
                        "calls": [{"name": tool["name"], "arguments": arguments}],
                        "clarification": None,
                        "forbidden_entities": [],
                        "spoken_aliases": {},
                    },
                    "provenance": {
                        "source": SOURCE,
                        "source_file": str(path.relative_to(intents_root)),
                        "sentence_index": (block.get("sentences") or []).index(sentence),
                        "block": block_index,
                        "revision": revision,
                        "license": LICENSE,
                    },
                })
                per_intent[intent] += 1

    cases_dir = out_dir / "cases"
    homes_dir = out_dir / "homes"
    cases_dir.mkdir(parents=True, exist_ok=True)
    homes_dir.mkdir(parents=True, exist_ok=True)
    with (cases_dir / "intents_dev.jsonl").open("w") as handle:
        for case in cases:
            handle.write(json.dumps(case) + "\n")
    for home_id, home in homes.items():
        with (homes_dir / f"{home_id}.json").open("w") as handle:
            json.dump(home, handle, indent=2)
            handle.write("\n")

    summary = {
        "sentences_read": sentences_read,
        "cases_written": len(cases),
        "homes_written": len(homes),
        "smallest_home_entities": min(len(home["entities"]) for home in homes.values()),
        "drops": dict(sorted(drops.items())),
        "unmapped_entity_domains": dict(sorted(unmapped_domains.items())),
        "cases_per_intent": dict(sorted(per_intent.items())),
        "calls_with_implied_domain": implied_domain_calls,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build SaySo eval cases from OHF-Voice intents tests.")
    parser.add_argument("--intents", required=True, type=Path, help="Path to the intents checkout")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for cases/ and homes/")
    args = parser.parse_args(argv)
    build(args.intents, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())