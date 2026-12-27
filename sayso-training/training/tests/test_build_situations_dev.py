from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

TRAINING = Path(__file__).resolve().parents[1]
ROOT = TRAINING.parent
for path in (ROOT, TRAINING, ROOT / "vendor" / "SaySo"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from adapters.schema import tool_schema_map, validate_tool_arguments, v2_openai_tools
from evals import cases as eval_cases
from generators.scenarios.core import type_words
from generators.tools import set_lock_cover_domain

SCRIPT = TRAINING / "scripts" / "build_situations_dev.py"
_spec = importlib.util.spec_from_file_location("build_situations_dev", SCRIPT)
assert _spec is not None and _spec.loader is not None
bsd = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bsd
_spec.loader.exec_module(bsd)

SCHEMAS = tool_schema_map(v2_openai_tools())

VERB_OPS = frozenset({"lock", "unlock", "pause", "play", "open", "close"})


def _spoken_type_word(utterance: str, entity: dict, capability: str, operation: str) -> str:
    lowered = utterance.casefold()
    for word in bsd._type_only_words(entity, capability, operation):
        if word.casefold() in lowered:
            return word
    return bsd._spoken_from_type_utterance(utterance)


def _word_fits(entity: dict, capability: str, operation: str, spoken: str) -> bool:
    return bsd._word_fits(entity, capability, operation, spoken)


def _build(tmp_path: Path, name: str = "out", against: Path | None = None, seed: int = bsd.SEED) -> tuple[Path, dict]:
    set_lock_cover_domain(False)
    out = tmp_path / name
    summary = bsd.build(out, seed=seed, against=against)
    return out, summary


def _load(out: Path):
    cases = eval_cases._read_jsonl(out / "cases" / "situations_dev.jsonl")
    homes = {path.stem: json.loads(path.read_text()) for path in sorted((out / "homes").glob("*.json"))}
    return cases, homes


def _call_schema_ok(call: dict) -> None:
    bare = call["name"].split("__", 1)[-1]
    error = validate_tool_arguments(bare, call["arguments"], SCHEMAS)
    assert error is None, call


def _infer_cap_op(case, home) -> tuple[str, str]:
    tag = case.tags[-1]
    if tag in {"type_only_one", "type_only_two"}:
        for capability in bsd.CAPABILITIES:
            targets = [e for e in home["entities"] if e["capability"] == capability]
            if len(targets) not in {1, 2}:
                continue
            for operation in bsd.ALLOWED_OPS[capability]:
                spoken = _spoken_type_word(case.utterance, targets[0], capability, operation)
                if all(_word_fits(entity, capability, operation, spoken) for entity in targets):
                    return capability, operation
    if tag == "shared_name":
        name = case.expected["calls"][0]["arguments"]["name"]
        sharing = [e for e in home["entities"] if e["name"] == name]
        domain = case.expected["calls"][0]["arguments"]["domain"][0]
        target = next(e for e in sharing if e["domain"] == domain)
        reverse = {
            "HassTurnOn": ("turn_on", "open", "lock", "start"),
            "HassTurnOff": ("turn_off", "close", "unlock"),
            "HassMediaPause": ("pause",),
            "HassMediaUnpause": ("play",),
            "HassMediaPlayerMute": ("mute",),
            "HassFanSetSpeed": ("set_speed",),
            "HassLightSet": ("set_brightness",),
            "HassSetPosition": ("set_position",),
            "HassVacuumStart": ("start",),
            "HassVacuumReturnToBase": ("return_home",),
        }
        bare = case.expected["calls"][0]["name"].split("__", 1)[-1]
        for operation in reverse.get(bare, ()):
            if operation in bsd.ALLOWED_OPS.get(target["capability"], ()):
                return target["capability"], operation
    if tag == "lock_cover":
        name = case.expected["calls"][0]["arguments"]["name"]
        entity = next(e for e in home["entities"] if e["name"] == name)
        bare = case.expected["calls"][0]["name"].split("__", 1)[-1]
        mapping = {
            "HassTurnOn": ("lock", "open"),
            "HassTurnOff": ("unlock", "close"),
            "HassSetPosition": ("set_position",),
        }
        for operation in mapping.get(bare, ()):
            if operation in bsd.ALLOWED_OPS[entity["capability"]]:
                return entity["capability"], operation
    if tag == "full_name":
        name = case.expected["calls"][0]["arguments"]["name"]
        entity = next(e for e in home["entities"] if e["name"] == name)
        bare = case.expected["calls"][0]["name"].split("__", 1)[-1]
        for operation in bsd.ALLOWED_OPS[entity["capability"]]:
            call = case.expected["calls"][0]
            if operation == "set_brightness" and bare == "HassLightSet":
                return entity["capability"], operation
            if operation == "set_speed" and bare == "HassFanSetSpeed":
                return entity["capability"], operation
            if operation == "set_position" and bare == "HassSetPosition":
                return entity["capability"], operation
            if operation in {"turn_on", "open", "lock", "start"} and bare == "HassTurnOn":
                return entity["capability"], operation
            if operation in {"turn_off", "close", "unlock"} and bare == "HassTurnOff":
                return entity["capability"], operation
            if operation == "pause" and bare == "HassMediaPause":
                return entity["capability"], operation
            if operation == "play" and bare == "HassMediaUnpause":
                return entity["capability"], operation
            if operation == "mute" and bare == "HassMediaPlayerMute":
                return entity["capability"], operation
            if operation == "return_home" and bare == "HassVacuumReturnToBase":
                return entity["capability"], operation
            if operation == "start" and bare == "HassVacuumStart":
                return entity["capability"], operation
    raise AssertionError(f"could not infer capability for {case.id}")


def test_template_coverage() -> None:
    for capability, operations in bsd.ALLOWED_OPS.items():
        for operation in operations:
            assert operation in bsd.UTTERANCE_TEMPLATES
            assert len(bsd.UTTERANCE_TEMPLATES[operation]) >= 5


def test_counts_loads_and_determinism(tmp_path: Path) -> None:
    out1, summary1 = _build(tmp_path, "one")
    assert summary1["cases_per_situation"] == {name: 30 for name in bsd.SITUATIONS}
    assert summary1["cases_written"] == 150
    cases, homes = _load(out1)
    assert len(cases) == 150
    assert Counter(case.tags[-1] for case in cases) == {name: 30 for name in bsd.SITUATIONS}
    raw_lines = (out1 / "cases" / "situations_dev.jsonl").read_text().splitlines()
    assert all(set(json.loads(line)) == set(eval_cases.REQUIRED_CASE_KEYS) for line in raw_lines)
    for case in cases:
        assert case.household in homes
        assert 12 <= len(homes[case.household]["entities"]) <= 25
    out2, _ = _build(tmp_path, "two")
    assert (out1 / "cases" / "situations_dev.jsonl").read_bytes() == (out2 / "cases" / "situations_dev.jsonl").read_bytes()


def test_schema_and_allowed_ops(tmp_path: Path) -> None:
    cases, homes = _load(_build(tmp_path)[0])
    for case in cases:
        home = homes[case.household]
        if case.expected["calls"]:
            for call in case.expected["calls"]:
                _call_schema_ok(call)
        capability, operation = _infer_cap_op(case, home)
        assert operation in bsd.ALLOWED_OPS[capability]
        if capability == "vacuums":
            assert operation in {"start", "return_home"}
        if capability in {"locks", "covers"}:
            assert operation not in {"turn_on", "turn_off"}


def test_type_only_one(tmp_path: Path) -> None:
    cases, homes = _load(_build(tmp_path)[0])
    group = [case for case in cases if case.tags[-1] == "type_only_one"]
    away = 0
    without_word = 0
    for case in group:
        home = homes[case.household]
        capability, operation = _infer_cap_op(case, home)
        targets = [e for e in home["entities"] if e["capability"] == capability]
        spoken = _spoken_type_word(case.utterance, targets[0], capability, operation)
        assert _word_fits(targets[0], capability, operation, spoken)
        assert "the lights" not in case.utterance.casefold()
        assert len(targets) == 1
        assert case.expected["response_type"] == "action"
        assert case.expected["calls"][0]["arguments"]["name"] == targets[0]["name"]
        away += targets[0]["area"] != home["satellite_area"]
        name_cf = targets[0]["name"].casefold()
        without_word += not any(part in name_cf for part in spoken.casefold().split())
    assert away >= 15
    assert without_word >= 15


def test_type_only_two(tmp_path: Path) -> None:
    cases, homes = _load(_build(tmp_path)[0])
    for case in cases:
        if case.tags[-1] != "type_only_two":
            continue
        home = homes[case.household]
        capability, operation = _infer_cap_op(case, home)
        targets = [e for e in home["entities"] if e["capability"] == capability]
        spoken = _spoken_type_word(case.utterance, targets[0], capability, operation)
        assert len(targets) == 2
        assert all(_word_fits(entity, capability, operation, spoken) for entity in targets)
        assert len({entity["area"] for entity in targets}) == 2
        assert all(entity["area"] != home["satellite_area"] for entity in targets)
        assert case.expected["response_type"] == "clarification"
        assert set(case.expected["clarification"]["candidates"]) == {entity["name"] for entity in targets}


def test_shared_name(tmp_path: Path) -> None:
    cases, homes = _load(_build(tmp_path)[0])
    same_room = 0
    different_room = 0
    for case in cases:
        if case.tags[-1] != "shared_name":
            continue
        home = homes[case.household]
        name = case.expected["calls"][0]["arguments"]["name"]
        sharing = [e for e in home["entities"] if e["name"] == name]
        assert len(sharing) == 2
        caps = {e["capability"] for e in sharing}
        assert len(caps) == 2
        capability, operation = _infer_cap_op(case, home)
        target = next(e for e in sharing if e["domain"] == case.expected["calls"][0]["arguments"]["domain"][0])
        lowered = case.utterance.casefold()
        other = next(e for e in sharing if e is not target)
        uses_type = any(word.casefold() in lowered for word in type_words(target))
        uses_verb_only = operation in VERB_OPS and not uses_type
        if uses_verb_only:
            assert operation in bsd.ALLOWED_OPS[target["capability"]]
            assert operation not in bsd.ALLOWED_OPS.get(other["capability"], ()) or (
                operation in {"open", "close"} and other["capability"] in {"lights", "fans", "switches"}
            )
        else:
            assert any(word.casefold() in lowered for word in type_words(target))
        if sharing[0]["area"] == sharing[1]["area"]:
            same_room += 1
        else:
            different_room += 1
    assert same_room > 0 and different_room > 0


def test_lock_cover_and_full_name(tmp_path: Path) -> None:
    cases, homes = _load(_build(tmp_path)[0])
    for case in cases:
        if case.tags[-1] == "lock_cover":
            home = homes[case.household]
            args = case.expected["calls"][0]["arguments"]
            target = next(e for e in home["entities"] if e["name"] == args["name"])
            assert target["domain"] in {"lock", "cover"}
            assert args["domain"] == [target["domain"]]
            assert args["name"].lower() in case.utterance.lower()
        if case.tags[-1] == "full_name":
            home = homes[case.household]
            name = case.expected["calls"][0]["arguments"]["name"]
            assert len([e for e in home["entities"] if e["name"] == name]) == 1
            assert name.lower() in case.utterance.lower()


def test_against_drops_exact_masked_matches_and_refills(tmp_path: Path) -> None:
    out, _ = _build(tmp_path, "base")
    cases, homes = _load(out)
    corpus = tmp_path / "corpus.jsonl"
    victims = cases[:5]
    with corpus.open("w") as handle:
        for case in victims:
            handle.write(json.dumps({"messages": [{"role": "user", "content": case.utterance}]}) + "\n")
    out2, summary2 = _build(tmp_path, "filtered", against=corpus)
    assert summary2["cases_per_situation"]["type_only_one"] == 30
    assert summary2["dropped"]["type_only_one"] >= 5
    filtered, homes2 = _load(out2)
    base_masked = {
        bsd._mask(
            case.utterance,
            [e["name"] for e in homes[case.household]["entities"]] + list(homes[case.household]["areas"]),
        )
        for case in victims
    }
    for case in filtered:
        if case.tags[-1] != "type_only_one":
            continue
        masked = bsd._mask(
            case.utterance,
            [e["name"] for e in homes2[case.household]["entities"]] + list(homes2[case.household]["areas"]),
        )
        assert masked not in base_masked


def test_against_exit_code_below_threshold(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.jsonl"
    with corpus.open("w") as handle:
        for situation in bsd.SITUATIONS:
            for index in range(90):
                case, _home = bsd._generate(situation, bsd.SEED, index)
                handle.write(json.dumps({"utterance": case["utterance"]}) + "\n")
    assert bsd.main(["--out", str(tmp_path / "filtered"), "--against", str(corpus)]) == 1


def test_against_exit_code_ok(tmp_path: Path) -> None:
    corpus = tmp_path / "empty.jsonl"
    corpus.write_text("")
    assert bsd.main(["--out", str(tmp_path / "filtered"), "--against", str(corpus)]) == 0


def test_no_comments_in_script() -> None:
    lines = SCRIPT.read_text().splitlines()
    assert all(not line.lstrip().startswith("#") or line.startswith("#!") for line in lines)
    assert '"""' not in SCRIPT.read_text() and "'''" not in SCRIPT.read_text()


def test_spoken_number_matches_call(tmp_path: Path) -> None:
    cases, _homes = _load(_build(tmp_path)[0])
    seen: set[str] = set()
    for case in cases:
        for call in case.expected["calls"]:
            for key in ("brightness", "percentage", "position"):
                if key not in call["arguments"]:
                    continue
                seen.add(key)
                numbers = re.findall(r"\d+", case.utterance)
                assert len(numbers) == 1, case
                assert int(numbers[0]) == call["arguments"][key], case
    assert seen == {"brightness", "percentage", "position"}


def test_no_the_before_possessive(tmp_path: Path) -> None:
    cases, _homes = _load(_build(tmp_path)[0])
    assert any("'s" in case.utterance for case in cases)
    for case in cases:
        assert not re.search(r"\bthe\s+[A-Za-z]+'s\b", case.utterance.casefold()), case


def test_switch_spoken_word_matches_name(tmp_path: Path) -> None:
    assert bsd._type_only_words({"name": "Kitchen Wall Switch", "capability": "switches", "device_class": "switch"}, "switches", "turn_on") == ["switch"]
    assert bsd._type_only_words({"name": "Switch", "capability": "switches", "device_class": "switch"}, "switches", "turn_off") == ["switch"]
    for name in ("Ravi's Smart Plug", "Kitchen Extension Socket", "Kitchen Mains Relay"):
        words = bsd._type_only_words({"name": name, "capability": "switches", "device_class": "outlet"}, "switches", "turn_on")
        assert words and set(words) <= {"plug", "outlet"}, name
    cases, homes = _load(_build(tmp_path)[0])
    switch_named = 0
    plug_named = 0
    for case in cases:
        if case.tags[-1] not in {"type_only_one", "type_only_two"}:
            continue
        home = homes[case.household]
        capability, operation = _infer_cap_op(case, home)
        if capability != "switches":
            continue
        targets = [entity for entity in home["entities"] if entity["capability"] == "switches"]
        spoken = bsd._spoken_from_type_utterance(case.utterance)
        for target in targets:
            name_cf = target["name"].casefold()
            if "switch" in name_cf:
                switch_named += 1
                assert spoken == "switch", case
            elif any(word in name_cf for word in ("plug", "socket", "relay")):
                plug_named += 1
                assert spoken in {"plug", "outlet"}, case
    assert switch_named > 0 and plug_named > 0


def test_unlock_templates_have_no_open_wording() -> None:
    templates = bsd.UTTERANCE_TEMPLATES["unlock"]
    assert len(templates) >= 5
    assert all("open" not in template.casefold() for template in templates)


def _corpus_row(user_text: str) -> dict:
    system = (
        "You are SaySo.\n"
        "Devices:\n"
        "## Area: Kitchen\n"
        "light.kitchen_lamp 'Kitchen Lamp' = unknown;\n"
        "light.kitchen_lamp 'kitchen lamp' = unknown;\n"
        "The current time and date is 12:00 PM on Thursday January 01, 2026\n"
        "User instruction:\n"
    )
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user_text}]}


def test_against_masks_corpus_row_with_its_own_names(tmp_path: Path) -> None:
    out, _ = _build(tmp_path, "base")
    cases, homes = _load(out)
    target = next(case for case in cases if case.tags[-1] == "full_name")
    home = homes[target.household]
    dev_name = target.expected["calls"][0]["arguments"]["name"]
    corpus_user = re.sub(re.escape(dev_name), "Kitchen Lamp", target.utterance, flags=re.IGNORECASE)
    assert corpus_user != target.utterance
    assert bsd._mask(corpus_user, ["Kitchen Lamp", "kitchen lamp", "Kitchen"]) == bsd._mask(
        target.utterance, bsd._home_names(home)
    )
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps(_corpus_row(corpus_user)) + "\n")
    out2, summary2 = _build(tmp_path, "filtered", against=corpus)
    assert summary2["dropped"]["full_name"] >= 1
    filtered, _ = _load(out2)
    assert target.utterance not in {case.utterance for case in filtered}


def test_against_keeps_dev_case_with_different_wording(tmp_path: Path) -> None:
    out, _ = _build(tmp_path, "base")
    cases, _ = _load(out)
    base_full = {case.utterance for case in cases if case.tags[-1] == "full_name"}
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps(_corpus_row("please dim the kitchen lamp a little")) + "\n")
    out2, summary2 = _build(tmp_path, "filtered", against=corpus)
    assert summary2["dropped"]["full_name"] == 0
    filtered, _ = _load(out2)
    assert {case.utterance for case in filtered if case.tags[-1] == "full_name"} == base_full