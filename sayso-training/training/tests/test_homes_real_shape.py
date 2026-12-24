from __future__ import annotations

import random

from generators.homes import (
    _REAL_SHAPE_MODEL_NAMES,
    _REAL_SHAPE_ROOMS,
    generate_home,
)

SIZES = (8, 16, 32, 64)
POOL_ROOMS = set(_REAL_SHAPE_ROOMS) - {"Bedroom"}


def test_zero_rate_matches_default_argument() -> None:
    for seed in range(20):
        for size in SIZES:
            rng_a = random.Random(seed)
            home_a = generate_home(seed, size, rng_a)
            rng_b = random.Random(seed)
            home_b = generate_home(seed, size, rng_b, real_shape_rate=0.0)
            assert home_a == home_b, (seed, size)
            assert rng_a.getstate() == rng_b.getstate(), (seed, size)


def test_real_shapes_appear_and_entity_keys_hold() -> None:
    default_keys = set(generate_home(0, 8, random.Random(0))["entities"][0].keys())
    seen_beds = False
    seen_pool_room = False
    seen_numbered = False
    seen_function_switch = False
    seen_model = False
    for index in range(40):
        size = 32 if index % 2 else 64
        home = generate_home(index, size, random.Random(index), real_shape_rate=1.0)
        areas = home["areas"]
        names = [entity["name"] for entity in home["entities"]]
        name_set = {name.casefold() for name in names}
        if "Bedroom" in areas and "Master Bedroom" not in areas:
            seen_beds = True
        if POOL_ROOMS & set(areas):
            seen_pool_room = True
        for name in names:
            if name.endswith(" 2"):
                stem = name[:-2]
                if stem.casefold() in name_set or f"{stem} 1".casefold() in name_set:
                    seen_numbered = True
        for entity in home["entities"]:
            assert set(entity.keys()) == default_keys
            name = entity["name"]
            if entity["capability"] == "switches":
                if name in {"Coffee Maker", "Space Heater", "Christmas Tree", "Fish Tank"}:
                    seen_function_switch = True
                elif name.casefold().endswith(" switch") or name.casefold().endswith(" lights"):
                    seen_function_switch = True
            if name in _REAL_SHAPE_MODEL_NAMES:
                noun = "tv" if entity["capability"] == "media_players" else "light"
                assert f"{entity['area']} {noun}" in entity["aliases"], name
                seen_model = True
    assert seen_beds
    assert seen_pool_room
    assert seen_numbered
    assert seen_function_switch
    assert seen_model


def test_names_stay_unique_within_real_shape_homes() -> None:
    for index in range(40):
        size = 32 if index % 2 else 64
        home = generate_home(index, size, random.Random(index), real_shape_rate=1.0)
        names = [entity["name"].casefold() for entity in home["entities"]]
        assert len(names) == len(set(names)), index