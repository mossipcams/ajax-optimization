from __future__ import annotations

import json
import sys
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING_ROOT))

from generators.context import system_prompt
from generators.tools import production_catalog
from generators.validation import gate_areas, gate_named_device_calls

HOME = {
    "areas": ["Study", "Pantry"],
    "entities": [
        {"name": "Pantry Floor Bot", "domain": "vacuum", "capability": "vacuums",
         "capabilities": ["start", "return_home", "clean_area"], "area": "Pantry", "aliases": [],
         "entity_id": "vacuum.pantry_floor_bot"},
        {"name": "Study Desk Light", "domain": "light", "capability": "lights",
         "capabilities": ["on", "off", "brightness"], "area": "Study", "aliases": [],
         "entity_id": "light.study_desk_light"},
    ],
}


def _row(call_name, arguments, utterance):
    return {
        "messages": [
            {"role": "system", "content": system_prompt(HOME, utterance), "train_on_turn": False},
            {"role": "user", "content": utterance, "train_on_turn": False},
            {
                "role": "assistant",
                "content": "",
                "train_on_turn": True,
                "tool_calls": [{
                    "id": "call_0", "type": "function",
                    "function": {"name": call_name, "arguments": json.dumps(arguments)},
                }],
            },
        ],
        "tools": production_catalog(HOME),
        "metadata": {},
    }


def test_clean_area_may_clean_an_area_other_than_the_vacuums_own():
    row = _row(
        "vacuum__HassVacuumCleanArea",
        {"name": "Pantry Floor Bot", "area": "Study"},
        "have the pantry floor bot clean the study",
    )
    assert gate_named_device_calls(row) is None
    assert gate_areas(row) is None


def test_non_clean_area_call_outside_its_area_is_still_rejected():
    row = _row(
        "intent__HassTurnOn",
        {"name": "Study Desk Light", "area": "Pantry"},
        "turn on the study desk light in the pantry",
    )
    assert gate_named_device_calls(row) == "target_outside_area"


def test_clean_area_with_an_area_not_in_the_home_is_still_unknown_area():
    row = _row(
        "vacuum__HassVacuumCleanArea",
        {"name": "Pantry Floor Bot", "area": "Conservatory"},
        "have the pantry floor bot clean the conservatory",
    )
    assert gate_named_device_calls(row) is None
    assert gate_areas(row) == "unknown_area"
