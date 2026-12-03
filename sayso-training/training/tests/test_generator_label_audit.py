from __future__ import annotations

import random
from pathlib import Path

from generators import row_generation
from generators.capability_registry import is_satellite
from generators.config import GeneratorConfig
from generators.deduplication import DuplicateTracker
from generators.homes import generate_home
from generators.scenarios import core as scenario_core
from generators.utterances import apply_generic_wording

ROOT = Path(__file__).resolve().parents[1]


def _entity(
    name: str,
    *,
    domain: str,
    capability: str,
    area: str,
    aliases: list[str] | None = None,
    device_class: str | None = None,
) -> dict:
    return {
        "name": name,
        "entity_id": f"{domain}.{name.casefold().replace(' ', '_')}",
        "domain": domain,
        "capability": capability,
        "area": area,
        "aliases": aliases if aliases is not None else [name],
        "device_class": device_class,
    }


def _light(name: str, area: str, aliases: list[str] | None = None) -> dict:
    return _entity(name, domain="light", capability="lights", area=area, aliases=aliases)


def _lighting_spec(target: dict, others: list[dict], area: str, expected_kind: str = "action") -> dict:
    return {
        "capability": "lights",
        "target_names": [target["name"]],
        "expected": {"kind": expected_kind, "calls": []},
        "home": {"entities": [target, *others], "sayso_entity_area": area},
    }


def test_area_scenario_with_every_shift_overlapping_returns_rejection(monkeypatch) -> None:
    monkeypatch.setattr(row_generation, "check_quality_eval_overlap", lambda text: True)
    monkeypatch.setattr(row_generation, "check_fuzzy_eval_overlap", lambda text: True)
    config = GeneratorConfig.from_yaml(ROOT / "configs" / "generation" / "smoke.yaml", repo_root=ROOT.parent)
    slot = {
        "index": 1351,
        "area_scenario": "unique_entity_across_home",
        "capability": "lights",
        "operation": "turn_on",
    }
    row, reason = row_generation.generate_row(
        slot, config, random.Random(1), excluded=set(), dup_tracker=DuplicateTracker()
    )
    assert row is None
    assert reason == "area_eval_overlap"


def test_generic_wording_falls_back_when_same_domain_device_in_room_matches_noun() -> None:
    target = _light("Kitchen Ceiling Light", "Kitchen")
    other = _light("Kitchen Reading Light", "Kitchen")
    spec = apply_generic_wording(_lighting_spec(target, [other], "Kitchen"))
    assert spec["spoken_targets"].get(target["name"], target["name"]) == target["name"]


def test_generic_wording_kept_when_no_other_device_in_room_matches_noun() -> None:
    target = _light("Office Desk Lamp", "Office")
    other = _light("Kitchen Reading Light", "Kitchen")
    spec = apply_generic_wording(_lighting_spec(target, [other], "Office"))
    assert spec["spoken_targets"][target["name"]] == "the Office light"


def test_generic_media_wording_falls_back_when_same_room_tv_matches_device_class() -> None:
    target = _entity(
        "Basement TCL TV", domain="media_player", capability="media_players", area="Basement",
        aliases=["Basement TCL TV"], device_class="tv",
    )
    other = _entity(
        "Basement Roku", domain="media_player", capability="media_players", area="Basement",
        device_class="tv",
    )
    spec = apply_generic_wording({
        "capability": "media_players",
        "target_names": [target["name"]],
        "expected": {"kind": "action", "calls": []},
        "home": {"entities": [target, other], "sayso_entity_area": "Basement"},
    })
    assert spec["spoken_targets"].get(target["name"], target["name"]) == target["name"]


def test_generic_wording_falls_back_when_phrase_equals_another_devices_alias() -> None:
    target = _light("Office Desk Lamp", "Office")
    switch = _entity(
        "Hall Switch", domain="switch", capability="switches", area="Hallway",
        aliases=["Hall Switch", "Office Light"],
    )
    spec = apply_generic_wording(_lighting_spec(target, [switch], "Office"))
    assert spec["spoken_targets"].get(target["name"], target["name"]) == target["name"]


def test_generic_wording_keeps_clarify_rows_generic() -> None:
    target = _light("Kitchen Ceiling Light", "Kitchen")
    other = _light("Kitchen Reading Light", "Kitchen")
    spec = apply_generic_wording(_lighting_spec(target, [other], "Kitchen", expected_kind="no_action"))
    assert spec["spoken_targets"][target["name"]] == "the Kitchen light"


def test_generic_wording_never_targets_a_satellite() -> None:
    satellite = _entity(
        "Kitchen Satellite", domain="media_player", capability="media_players", area="Kitchen",
        device_class="speaker",
    )
    spec = apply_generic_wording({
        "capability": "media_players",
        "target_names": [satellite["name"]],
        "expected": {"kind": "action", "calls": []},
        "home": {"entities": [satellite], "sayso_entity_area": "Kitchen"},
    })
    assert spec["spoken_targets"].get(satellite["name"], satellite["name"]) == satellite["name"]


def test_generic_contrast_never_targets_a_satellite() -> None:
    for index in range(300):
        home = generate_home(index, 32, random.Random(index))
        cap_entities = [entity for entity in home["entities"] if entity["capability"] == "media_players"]
        for operation in ("turn_on", "turn_off"):
            generic = scenario_core._generic_contrast_target(
                home, cap_entities, "media_players", operation, index, 20260917
            )
            assert generic is None or not is_satellite(generic[0])


def test_generic_contrast_names_a_lone_tv_in_the_room_by_its_device_class() -> None:
    tv = _entity(
        "Living Room TV", domain="media_player", capability="media_players", area="Living Room",
        device_class="tv",
    )
    tv["capabilities"] = ["on", "off", "play", "pause", "volume", "volume_step", "mute", "next", "previous", "search"]
    light = _light("Kitchen Ceiling Light", "Living Room")
    phrases = set()
    for index in range(300):
        home = {"entities": [tv, light], "sayso_entity_area": "Living Room"}
        generic = scenario_core._generic_contrast_target(
            home, [tv], "media_players", "turn_off", index, 20260917
        )
        if generic is not None:
            assert generic[0] is tv
            phrases.add(generic[1])
    assert phrases and phrases <= {"the living room tv", "the tv in the living room"}, phrases


def test_generic_contrast_never_names_a_lone_satellite_in_the_room() -> None:
    satellite = _entity(
        "Living Room Satellite", domain="media_player", capability="media_players", area="Living Room",
        device_class="speaker",
    )
    satellite["capabilities"] = ["on", "off", "play", "pause", "volume", "volume_step", "mute", "next", "previous", "search"]
    light = _light("Kitchen Ceiling Light", "Living Room")
    for index in range(300):
        home = {"entities": [satellite, light], "sayso_entity_area": "Living Room"}
        assert scenario_core._generic_contrast_target(
            home, [satellite], "media_players", "turn_off", index, 20260917
        ) is None


def test_contrast_phrase_falls_back_when_another_device_in_room_matches_noun() -> None:
    from generators.grounding import contrast_spoken

    target = _light("Kitchen Ceiling Light", "Kitchen")
    other = _light("Hall Ceiling Light", "Kitchen")
    home = {"entities": [target, other], "sayso_entity_area": "Kitchen"}
    assert contrast_spoken([(home, {"kind": "action"})], target["name"], "Ceiling Light") == target["name"]
    assert contrast_spoken([(home, {"kind": "no_action"})], target["name"], "Ceiling Light") == "the ceiling light"


def test_correction_never_targets_a_satellite() -> None:
    for index in range(300):
        home = generate_home(index, 32, random.Random(index))
        area = home["sayso_entity_area"]
        satellite = _entity(
            "Bathroom Sayso Satellite", domain="media_player", capability="media_players", area=area,
            device_class="speaker",
        )
        satellite["floor"] = "Main Floor"
        capabilities = ["on", "off", "play", "pause", "volume", "volume_step", "mute", "next", "previous", "search"]
        satellite["capabilities"] = capabilities
        speaker = _entity(
            "Zed Speaker", domain="media_player", capability="media_players", area=area, device_class="speaker",
        )
        speaker["floor"] = "Main Floor"
        speaker["capabilities"] = capabilities
        home["entities"].extend([satellite, speaker])
        scenario = scenario_core.build_scenario(
            index=index, seed=20260917, capability="media_players", operation="turn_on", home_size=32,
            home=home, inject_missing=False, family="correction",
        )
        target = scenario.get("target_entity")
        assert target is None or not is_satellite(target), index
