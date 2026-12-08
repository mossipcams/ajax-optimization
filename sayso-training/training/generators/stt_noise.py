
from __future__ import annotations

import random
import re
from typing import Callable

_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_WORD_TO_INT: dict[str, int] = {word: idx for idx, word in enumerate(_ONES)}
for tens_idx, tens_word in enumerate(_TENS[2:], start=2):
    if not tens_word:
        continue
    _WORD_TO_INT[tens_word] = tens_idx * 10
    for ones_idx, ones_word in enumerate(_ONES[1:10], start=1):
        _WORD_TO_INT[f"{tens_word} {ones_word}"] = tens_idx * 10 + ones_idx

_ASR_TOKEN_MAP: dict[str, str] = {
    "lite": "light",
    "van": "fan",
    "blends": "blinds",
    "lok": "lock",
    "garaj": "garage",
    "teevee": "tv",
    "lamb": "lamp",
    "swish": "switch",
    "speker": "speaker",
    "vacuume": "vacuum",
    "heeter": "heater",
    "thermastat": "thermostat",
    "prug": "plug",
}


def _int_to_words(value: int) -> str | None:
    if value == 100:
        return "one hundred"
    if 0 <= value < len(_ONES):
        return _ONES[value]
    if 10 <= value < 100 and value % 10 == 0:
        return _TENS[value // 10]
    if 10 < value < 100:
        tens, ones = divmod(value, 10)
        return f"{_TENS[tens]} {_ONES[ones]}"
    return None


def _number_variant(match: re.Match[str]) -> str:
    token = match.group(1)
    value = int(token)
    words = _int_to_words(value)
    suffix = match.group(2) or ""
    if words:
        return words + (" percent" if suffix else "")
    return token + suffix


def _word_number_variant(match: re.Match[str]) -> str:
    token = match.group(0).casefold()
    value = _WORD_TO_INT.get(token)
    if value is not None:
        return str(value)
    return match.group(0)


def _stem(token: str) -> str:
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


def fold_stt_text(text: str) -> str:
    folded = text.casefold()
    folded = re.sub(r"\blibrarian\b", "living room", folded)
    folded = re.sub(r"\bribbon\b", "living", folded)
    folded = re.sub(r"\blivingium\b", "living room", folded)
    folded = re.sub(r"\blittle(?= lights?\b)", "living room", folded)
    folded = re.sub(r"t\s*\.?\s*v", "tv", folded)
    tokens = re.findall(r"[a-z0-9]+", folded)
    mapped = [_stem(_ASR_TOKEN_MAP.get(token, token)) for token in tokens]
    return " ".join(mapped)


def utterance_contains_target(text: str, name: str) -> bool:
    folded = fold_stt_text(text)
    canonical = fold_stt_text(name)
    if not canonical:
        return True
    if canonical in folded or canonical.replace(" ", "") in folded.replace(" ", ""):
        return True
    name_tokens = [token for token in canonical.split() if token not in {"the", "a", "an"}]
    text_tokens = set(folded.split())
    if name_tokens and all(token in text_tokens for token in name_tokens):
        return True
    tokens = name.casefold().strip().split()
    if len(tokens) == 1 and tokens[0].isalpha() and len(tokens[0]) >= 2:
        letters = list(tokens[0])
        spaced = r"\b" + r"\s*\.?\s*".join(re.escape(letter) for letter in letters) + r"\b"
        if re.search(spaced, text.casefold()):
            return True
        if tokens[0] == "tv" and re.search(r"\bteevee\b", text.casefold()):
            return True
    return False


def _device_noun(word: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<=\S )\b{word}\b(?=\s*(?:$|[?.!,;]|to\s+\d|now\b|please\b))",
        re.I,
    )


def _corruption_pool() -> tuple[tuple[re.Pattern[str], "str | Callable[[re.Match[str]], str]", str], ...]:
    return (
        (re.compile(r"\blight\b", re.I), "lite", "homophone_light"),
        (re.compile(r"\bfan\b", re.I), "van", "consonant_fan"),
        (re.compile(r"\boutlet\b", re.I), "out let", "word_boundary_outlet"),
        (re.compile(r"\bTV\b", re.I), "T V", "letter_spaced_tv"),
        (re.compile(r"\bTV\b", re.I), "T.V.", "punctuated_tv"),
        (re.compile(r"\bTV\b", re.I), "teevee", "phonetic_tv"),
        (re.compile(r"\bblinds\b", re.I), "blends", "vowel_blinds"),
        (re.compile(r"\bgarage\b", re.I), "garaj", "phonetic_garage"),
        (re.compile(r"\block\b", re.I), "lok", "phonetic_lock"),
        (_device_noun("lamp"), "lamb", "homophone_lamp"),
        (_device_noun("switch"), "swish", "homophone_switch"),
        (_device_noun("speaker"), "speker", "vowel_speaker"),
        (_device_noun("vacuum"), "vacuume", "phonetic_vacuum"),
        (_device_noun("heater"), "heeter", "dropped_letter_heater"),
        (_device_noun("thermostat"), "thermastat", "transposed_thermostat"),
        (_device_noun("plug"), "prug", "phonetic_plug"),
        (re.compile(r"\bthe\b", re.I), "", "dropped_article"),
        (re.compile(r"\b(\d{1,3})(?:(%)|\b)"), _number_variant, "number_variant"),
        (
            re.compile(
                r"\b("
                + "|".join(sorted(_WORD_TO_INT.keys(), key=len, reverse=True))
                + r")\b",
                re.I,
            ),
            _word_number_variant,
            "number_variant",
        ),
    )


_CORRUPTIONS = _corruption_pool()

_LIVING_ROOM = re.compile(r"\bliving room\b", re.I)
_LIVING_ROOM_LIGHT = re.compile(r"\bliving room(?= lights?\b)", re.I)
# Leftover wake word from satellite captures ("kda turn on the tv").
_WAKE_PREFIXES = ("kda", "koda")
WAKE_PREFIX_RATE = 0.25
_FILLER = re.compile(
    r"\b(the|a|an|uh|um|please|just|like|could you|can you|for me)\b",
    re.I,
)


def _protected(utterance: str, corrupted: str, target_names: list[str] | None) -> bool:
    if not target_names:
        return True
    for name in target_names:
        if utterance_contains_target(utterance, name) and not utterance_contains_target(
            corrupted, name
        ):
            return False
    return True


def apply_log_stt_noise(
    utterance: str,
    rng: random.Random,
    *,
    target_names: list[str] | None = None,
) -> tuple[str, str | None]:
    candidates: list[tuple[str, str]] = []
    if _LIVING_ROOM.search(utterance):
        candidates.append((_LIVING_ROOM.sub("ribbon room", utterance, count=1), "log_living_ribbon"))
        candidates.append((_LIVING_ROOM.sub("librarian", utterance, count=1), "log_living_librarian"))
        candidates.append((_LIVING_ROOM.sub("livingium", utterance, count=1), "log_living_livingium"))
    if _LIVING_ROOM_LIGHT.search(utterance):
        candidates.append((_LIVING_ROOM_LIGHT.sub("little", utterance, count=1), "log_living_little"))
    dropped = _FILLER.sub("", utterance, count=1)
    if dropped != utterance:
        candidates.append((dropped, "log_dropped_filler"))
    order = list(_CORRUPTIONS[:9])
    rng.shuffle(order)
    for pattern, replacement, kind in order:
        corrupted = pattern.sub(replacement if callable(replacement) else replacement, utterance, count=1)
        if corrupted != utterance:
            candidates.append((corrupted, f"log_{kind}"))
            break
    punct = utterance.rstrip()
    if not punct.endswith((".", "?", "!")):
        candidates.append((punct + ".", "log_trailing_period"))
    if utterance and not utterance.isupper():
        candidates.append((utterance.upper() if rng.random() < 0.5 else utterance.lower(), "log_casing"))
    rng.shuffle(candidates)
    selected: tuple[str, str | None] = (utterance, None)
    for corrupted, kind in candidates:
        cleaned = " ".join(corrupted.split())
        if cleaned == " ".join(utterance.split()):
            continue
        if not _protected(utterance, cleaned, target_names):
            continue
        selected = (cleaned, kind)
        break
    text, _kind = selected
    if utterance and rng.random() < WAKE_PREFIX_RATE:
        prefixed = f"{rng.choice(_WAKE_PREFIXES)} {text}"
        if _protected(utterance, prefixed, target_names):
            return " ".join(prefixed.split()), "log_wake_prefix"
    return text, _kind


def apply_stt_noise(
    utterance: str,
    rng: random.Random,
    *,
    target_names: list[str] | None = None,
    force_transform: bool = False,
) -> tuple[str, str | None]:
    order = list(_CORRUPTIONS)
    rng.shuffle(order)
    for pattern, replacement, kind in order:
        corrupted = pattern.sub(replacement if callable(replacement) else replacement, utterance)
        if corrupted == utterance:
            continue
        if not _protected(utterance, corrupted, target_names):
            continue
        return " ".join(corrupted.split()), kind
    if force_transform and utterance:
        changed = utterance.replace(" the ", " ", 1).strip()
        return changed, "forced_article_drop" if changed != utterance else None
    return utterance, None
