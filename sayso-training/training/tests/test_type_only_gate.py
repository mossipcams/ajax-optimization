from __future__ import annotations

import json
import sys
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING_ROOT))

from generators.config import GeneratorConfig
from generators.context import system_prompt
from generators.pipeline import run_generation
from generators.tools import production_catalog
from generators.validation import _static_entities, gate_call_referents


def _entity(name, domain, area, capability=None, entity_id=None):
    return {
        "name": name,
        "domain": domain,
        "capability": capability,
        "capabilities": [],
        "area": area,
        "aliases": [],
        "entity_id": entity_id or f"{domain}.{name.casefold().replace(' ', '_')}",
    }


def _home(*entities, satellite_area="Bathroom"):
    areas = list(dict.fromkeys(entity["area"] for entity in entities))
    return {
        "areas": areas,
        "sayso_entity_area": satellite_area,
        "entities": list(entities),
    }


def _row(home, utterance, name, domain, tool="intent__HassTurnOn", arguments=None):
    assistant = {
        "role": "assistant",
        "content": "",
        "train_on_turn": True,
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {
                    "name": tool,
                    "arguments": json.dumps(arguments if arguments is not None else {"name": name, "domain": [domain]}),
                },
            }
        ],
    }
    return {
        "messages": [
            {"role": "system", "content": system_prompt(home, utterance), "train_on_turn": False},
            {"role": "user", "content": utterance, "train_on_turn": False},
            assistant,
        ],
        "tools": production_catalog(home),
        "metadata": {},
    }


def _pass(home, utterance, name, domain, **kwargs):
    assert gate_call_referents(_row(home, utterance, name, domain, **kwargs)) is None


def _reject(home, utterance, name, domain, **kwargs):
    assert gate_call_referents(_row(home, utterance, name, domain, **kwargs)) == "unreferenced_call_target"


def test_sole_light_outside_satellite_passes_with_type_word():
    home = _home(
        _entity("Den Ceiling Light", "light", "Den", "lights"),
        _entity("Kitchen Speaker", "media_player", "Kitchen", "media_players"),
    )
    _pass(home, "turn on the light", "Den Ceiling Light", "light")


def test_sole_light_in_satellite_area_passes_without_any_area_word():
    home = _home(
        _entity("Bathroom Mirror Light", "light", "Bathroom", "lights"),
        _entity("Kitchen Speaker", "media_player", "Kitchen", "media_players"),
    )
    _pass(home, "turn on the light", "Bathroom Mirror Light", "light")


def test_second_light_anywhere_rejects():
    home = _home(
        _entity("Den Ceiling Light", "light", "Den", "lights"),
        _entity("Kitchen Ceiling Light", "light", "Kitchen", "lights"),
    )
    _reject(home, "turn on the light", "Den Ceiling Light", "light")


def test_named_area_rejects_even_when_sole():
    home = _home(
        _entity("Den Ceiling Light", "light", "Den", "lights"),
        _entity("Kitchen Speaker", "media_player", "Kitchen", "media_players"),
    )
    _reject(home, "turn on the light in the Kitchen", "Den Ceiling Light", "light")


def test_plural_lights_rejects_even_when_sole():
    home = _home(
        _entity("Den Ceiling Light", "light", "Den", "lights"),
        _entity("Kitchen Speaker", "media_player", "Kitchen", "media_players"),
    )
    _reject(home, "turn off the lights", "Den Ceiling Light", "light")


def test_lamp_word_rejects_for_sole_light():
    home = _home(
        _entity("Den Ceiling Light", "light", "Den", "lights"),
        _entity("Kitchen Speaker", "media_player", "Kitchen", "media_players"),
    )
    _reject(home, "turn on the lamp", "Den Ceiling Light", "light")


def test_sole_cover_passes_with_curtains_word():
    home = _home(
        _entity("Den Window", "cover", "Den", "covers"),
        _entity("Kitchen Speaker", "media_player", "Kitchen", "media_players"),
    )
    _pass(home, "close the curtains", "Den Window", "cover")


def test_sole_cover_passes_with_blinds_word():
    home = _home(
        _entity("Den Window", "cover", "Den", "covers"),
        _entity("Kitchen Speaker", "media_player", "Kitchen", "media_players"),
    )
    _pass(home, "open the blinds", "Den Window", "cover")


def test_sole_cover_passes_with_shades_word():
    home = _home(
        _entity("Den Window", "cover", "Den", "covers"),
        _entity("Kitchen Speaker", "media_player", "Kitchen", "media_players"),
    )
    _pass(home, "raise the shades", "Den Window", "cover")


def test_fan_word_rejects_when_call_targets_sole_light():
    home = _home(
        _entity("Den Ceiling Light", "light", "Den", "lights"),
        _entity("Kitchen Speaker", "media_player", "Kitchen", "media_players"),
    )
    _reject(home, "turn on the fan", "Den Ceiling Light", "light")


def test_second_vacuum_rejects():
    home = _home(
        _entity("CleanBot", "vacuum", "Den", "vacuums"),
        _entity("Kitchen Vacuum", "vacuum", "Kitchen", "vacuums"),
    )
    _reject(home, "start the robot vacuum", "CleanBot", "vacuum", tool="intent__HassVacuumStart")


def test_second_lock_rejects():
    home = _home(
        _entity("Front Door Lock", "lock", "Entry", "locks"),
        _entity("Back Door Lock", "lock", "Den", "locks"),
    )
    _reject(home, "lock the door", "Front Door Lock", "lock")


def test_no_type_word_rejects_when_sole():
    home = _home(
        _entity("Den Ceiling Light", "light", "Den", "lights"),
        _entity("Kitchen Speaker", "media_player", "Kitchen", "media_players"),
    )
    _reject(home, "turn it on", "Den Ceiling Light", "light")


def test_satellites_do_not_count_against_sole_device():
    home = _home(
        _entity("Den Ceiling Light", "light", "Den", "lights"),
        _entity("Bathroom Satellite", "media_player", "Bathroom", "media_players"),
        _entity("Kitchen Satellite", "light", "Kitchen", "lights"),
    )
    _pass(home, "turn on the light", "Den Ceiling Light", "light")


def test_satellite_target_passes_when_it_is_the_only_media_player():
    home = _home(
        _entity("Bathroom Satellite", "media_player", "Bathroom", "media_players"),
        _entity("Den Ceiling Light", "light", "Den", "lights"),
    )
    _pass(home, "turn on the speaker", "Bathroom Satellite", "media_player")


def test_satellite_target_rejects_when_a_real_device_shares_domain():
    home = _home(
        _entity("Kitchen Satellite", "media_player", "Kitchen", "media_players"),
        _entity("Den Speaker", "media_player", "Den", "media_players"),
    )
    _reject(home, "turn on the speaker", "Kitchen Satellite", "media_player")


def test_sole_vacuum_passes_with_robot_vacuum_word():
    home = _home(
        _entity("Robo", "vacuum", "Den", "vacuums"),
        _entity("Kitchen Speaker", "media_player", "Kitchen", "media_players"),
    )
    _pass(home, "start the robot vacuum", "Robo", "vacuum", tool="intent__HassVacuumStart")


def test_sole_lock_passes_with_door_word():
    home = _home(
        _entity("Front Door Lock", "lock", "Entry", "locks"),
        _entity("Den Ceiling Light", "light", "Den", "lights"),
    )
    _pass(home, "lock the door", "Front Door Lock", "lock")


def test_sole_climate_passes_with_air_conditioning_word():
    home = _home(
        _entity("Den Thermostat", "climate", "Den", "climate"),
        _entity("Den Ceiling Light", "light", "Den", "lights"),
    )
    _pass(home, "turn on the air conditioning", "Den Thermostat", "climate")


def test_sole_cover_passes_with_garage_door_word():
    home = _home(
        _entity("Garage Door", "cover", "Garage", "covers"),
        _entity("Den Ceiling Light", "light", "Den", "lights"),
    )
    _pass(home, "open the garage door", "Garage Door", "cover")


def test_sole_switch_passes_with_plug_word():
    home = _home(
        _entity("Den Plug", "switch", "Den", "switches"),
        _entity("Den Ceiling Light", "light", "Den", "lights"),
    )
    _pass(home, "turn on the plug", "Den Plug", "switch")


def test_v26_sample_with_type_only_knob_on_has_no_invalid_rows_and_outside_satellite_sole_devices(tmp_path):
    training = Path(__file__).resolve().parents[1]
    config = GeneratorConfig.from_yaml(training / "configs" / "generation" / "full_sft_v18_compact_v26.yaml", repo_root=training.parent)
    config.count = 600
    config.seed = 20261222
    config.type_only_rate = 0.5
    config.output_path = tmp_path / "type_only_sole_device.jsonl"
    config.manifest_path = tmp_path / "type_only_sole_device.manifest.json"
    result = run_generation(config)
    assert len(result["rows"]) == 600
    assert result["stats"]["hygiene"]["invalid_rows"] == 0
    outside = 0
    checked = 0
    for row in result["rows"]:
        if row["metadata"].get("variant_tag") != "type_only":
            continue
        checked += 1
        system = next(message["content"] for message in row["messages"] if message["role"] == "system")
        satellite_line = next(line for line in system.splitlines() if line.startswith("satellite_area: "))
        satellite_area = satellite_line.split(": ", 1)[1].strip()
        call = next(call for message in row["messages"] if message.get("tool_calls") for call in message["tool_calls"])
        target_name = json.loads(call["function"]["arguments"])["name"]
        entry = next(entry for entry in _static_entities(system) if target_name in entry["names"])
        if entry["areas"] and entry["areas"][0] != satellite_area:
            outside += 1
    assert checked >= 1
    assert outside * 3 >= checked, (outside, checked)
