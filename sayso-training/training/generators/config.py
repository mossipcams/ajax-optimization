
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from generators.capability_registry import CAPABILITIES, HOME_SIZE_WEIGHTS, TIER_PROPORTIONS
from generators.planning import PRIMARY_FAMILIES

DEFAULT_TRAIN_COUNT = 40_000
DEFAULT_SEED = 20260905
DEFAULT_TOKEN_BUDGET = 8192
DEFAULT_STT_RATE = 0.15
DEFAULT_MAX_ATTEMPTS_MULTIPLIER = 20
DEFAULT_NEAR_DUPLICATE_LIMIT = 8
DEFAULT_TOKENIZER = "LiquidAI/LFM2.5-230M-Base"

PAIR_KINDS = ("withheld_tool",)


def default_allocations() -> dict[str, float]:
    return {family: 1.0 / len(PRIMARY_FAMILIES) for family in PRIMARY_FAMILIES}


@dataclass
class GeneratorConfig:

    count: int = DEFAULT_TRAIN_COUNT
    seed: int = DEFAULT_SEED
    split: str = "train"
    output_path: Path = field(
        default_factory=lambda: Path("training/datasets/synthetic_v3_train.jsonl")
    )
    manifest_path: Path | None = None
    recipe_path: Path | None = None
    recipe_version: int = 1
    allocations: dict[str, float] = field(default_factory=dict)
    tier_proportions: dict[int, float] = field(default_factory=lambda: dict(TIER_PROPORTIONS))
    home_size_weights: dict[int, int] = field(default_factory=lambda: dict(HOME_SIZE_WEIGHTS))
    stt_noise_rate: float = DEFAULT_STT_RATE
    stt_log_rate: float = 0.0
    paraphrase_enabled: bool = False
    paraphrase_variants: int = 0
    token_budget: int = DEFAULT_TOKEN_BUDGET
    tokenizer_model: str = DEFAULT_TOKENIZER
    schema_path: Path = field(
        default_factory=lambda: Path("schemas/sayso-tool-schema-v2.json")
    )
    near_duplicate_limit: int = DEFAULT_NEAR_DUPLICATE_LIMIT
    max_attempts_multiplier: int = DEFAULT_MAX_ATTEMPTS_MULTIPLIER
    grounding_rate: float = 0.0
    discrimination_rate: float = 0.0
    bare_name_rate: float = 0.0
    real_shape_rate: float = 0.0
    floor_word_name_rate: float = 0.0
    switch_spoken_as_light_rate: float = 0.0
    shared_word_disambig_rate: float = 0.0
    appliance_plug_rate: float = 0.0
    generic_noun_extended_rate: float = 0.0
    colour_vocab_extended_rate: float = 0.0
    lamp_alias_lamps_only: bool = False
    absent_device_rate: float = 0.0
    absent_device_type_share: float = 0.0
    unique_reference_rate: float = 0.0
    alias_shared_head_rate: float = 0.0
    clean_area_elsewhere_rate: float = 0.0
    lock_cover_domain: bool = False
    prefix_named_timer_rate: float = 0.0
    lock_light_pair_rate: float = 0.0
    shared_name_rate: float = 0.0
    type_only_rate: float = 0.0
    type_only_ask_rate: float = 0.0
    wide_lock_cover_names_rate: float = 0.0
    area_distribution_path: Path | None = None
    min_positive_per_operation: int = 1
    min_positive_per_tool: int = 1
    min_behavior_share: float = 0.005
    recipe_count: int = 0
    max_absence_rate: float = 0.10
    get_datetime_positive_min: int = 1
    exclude_prompts_path: Path | None = None
    real_home_path: Path | None = None
    real_home_rate: float = 0.0
    real_home_entity_cap: int = 0
    synthetic_only: bool = False
    wording_pile: dict[str, Any] | None = None
    pair_rates: dict[str, float] = field(default_factory=dict)
    ordinary_ops: tuple[tuple[str, str], ...] = ()
    prompt_format: str = "sayso"

    def __post_init__(self) -> None:
        if self.synthetic_only:
            self.real_home_path = None
            self.real_home_rate = 0.0
        if self.real_home_rate and not self.real_home_path:
            raise ValueError("real_home_rate needs real_home_path")
        if self.allocations:
            total = sum(self.allocations.values())
            if abs(total - 1.0) > 0.02:
                raise ValueError(f"allocations must sum to ~1.0, got {total:.4f}")
        for name in (
            "grounding_rate",
            "discrimination_rate",
            "bare_name_rate",
            "real_shape_rate",
            "floor_word_name_rate",
            "switch_spoken_as_light_rate",
            "shared_word_disambig_rate",
            "appliance_plug_rate",
            "generic_noun_extended_rate",
            "colour_vocab_extended_rate",
            "absent_device_type_share",
            "unique_reference_rate",
            "alias_shared_head_rate",
            "clean_area_elsewhere_rate",
            "prefix_named_timer_rate",
            "lock_light_pair_rate",
            "shared_name_rate",
            "type_only_rate",
            "type_only_ask_rate",
            "wide_lock_cover_names_rate",
            "stt_log_rate",
            "min_behavior_share",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1], got {value}")
        for name, rate in self.pair_rates.items():
            if name not in PAIR_KINDS:
                raise ValueError(f"unknown pair kind {name!r}, expected one of {PAIR_KINDS}")
            if not 0.0 <= rate <= 1.0:
                raise ValueError(f"pair_rates[{name!r}] must be within [0, 1], got {rate}")
        if self.shared_name_rate > 0.0 and not self.lock_cover_domain:
            raise ValueError("shared_name_rate requires lock_cover_domain")
        if self.grounding_rate + self.discrimination_rate > 1.0:
            raise ValueError(
                "grounding_rate + discrimination_rate must be <= 1, "
                f"got {self.grounding_rate} + {self.discrimination_rate}"
            )
        if self.ordinary_ops:
            from generators.planning import _action_ops

            for cap_name, op_name in self.ordinary_ops:
                if cap_name not in CAPABILITIES or op_name not in _action_ops(CAPABILITIES[cap_name]):
                    raise ValueError(f"unknown ordinary_op {cap_name}.{op_name}")
        from generators.context import set_prompt_format

        set_prompt_format(self.prompt_format)
        from generators.utterances import set_wording_pile

        if self.wording_pile is None:
            set_wording_pile(None)
        else:
            share = float(self.wording_pile.get("share", 0.0))
            if not 0.0 <= share <= 1.0:
                raise ValueError(f"wording_pile.share must be within [0, 1], got {share}")
            set_wording_pile(self.wording_pile)
        from generators.homes import set_floor_word_name_rate

        set_floor_word_name_rate(self.floor_word_name_rate)
        from generators.homes import set_wide_lock_cover_names_rate

        set_wide_lock_cover_names_rate(self.wide_lock_cover_names_rate)
        from generators.gold import set_clean_area_elsewhere_rate

        set_clean_area_elsewhere_rate(self.clean_area_elsewhere_rate)
        from generators.tools import set_lock_cover_domain

        set_lock_cover_domain(self.lock_cover_domain)

    def scaled_floor(self, floor: int) -> int:
        if floor > 0 and self.recipe_count and 0 < self.count < self.recipe_count:
            return max(1, floor * self.count // self.recipe_count)
        return floor

    def max_attempts(self) -> int:
        return self.count * self.max_attempts_multiplier

    @classmethod
    def from_yaml(cls, path: Path | str, repo_root: Path | None = None) -> GeneratorConfig:
        recipe_path = Path(path).resolve()
        if repo_root is None:
            raise ValueError(
                "repo_root is required when loading a recipe from YAML "
                "(pass the repository root, not training/)"
            )
        raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
        root = repo_root
        gen = raw.get("generation", {})
        real = raw.get("real_home", {})
        coverage = raw.get("coverage", {})
        cross = raw.get("cross_cutting", {}).get("area", {})
        schema = raw.get("schema", {})
        tokenizer = raw.get("tokenizer", {})
        output = Path(raw["output"])
        if not output.is_absolute():
            output = root / output
        manifest = raw.get("manifest")
        manifest_path = Path(manifest) if manifest else output.with_suffix(".manifest.json")
        if not manifest_path.is_absolute():
            manifest_path = root / manifest_path
        area_path = cross.get("distribution")
        area_distribution_path = None
        if cross.get("enabled") and area_path:
            area_distribution_path = Path(area_path)
            if not area_distribution_path.is_absolute():
                area_distribution_path = root / area_distribution_path
        schema_path = Path(schema.get("path", "schemas/sayso-tool-schema-v2.json"))
        if not schema_path.is_absolute():
            schema_path = root / schema_path
        real_home = real.get("path")
        real_home_path = Path(real_home) if real_home else None
        if real_home_path and not real_home_path.is_absolute():
            real_home_path = root / real_home_path
        allocations = raw.get("allocations", {})
        parsed_ordinary_ops = []
        ops_raw = raw.get("ordinary_ops") or ()
        if isinstance(ops_raw, dict):
            op_entries = [(entry, weight) for entry, weight in ops_raw.items()]
        else:
            op_entries = [(entry, 1) for entry in ops_raw]
        for entry, weight in op_entries:
            if not isinstance(weight, int) or isinstance(weight, bool) or weight <= 0:
                raise ValueError(
                    f"ordinary_ops[{entry!r}] weight must be a positive int, got {weight!r}"
                )
            cap_name, _, op_name = str(entry).partition(".")
            if not op_name:
                raise ValueError(f"ordinary_ops entry {entry!r} must be 'capability.operation'")
            parsed_ordinary_ops.extend([(cap_name, op_name)] * weight)
        ordinary_ops = tuple(parsed_ordinary_ops)
        pile = raw.get("wording_pile") or {}
        wording_pile = None
        if pile.get("path"):
            pile_path = Path(pile["path"])
            if not pile_path.is_absolute():
                pile_path = root / pile_path
            wording_pile = {
                "path": pile_path,
                "sha256": str(pile.get("sha256", "")),
                "share": float(pile.get("share", 0.0)),
            }
        return cls(
            count=int(raw["count"]),
            seed=int(raw["seed"]),
            split=str(raw.get("split", "train")),
            output_path=output,
            manifest_path=manifest_path,
            recipe_path=recipe_path,
            recipe_version=int(raw.get("version", 1)),
            allocations={k: float(v) for k, v in allocations.items()},
            stt_noise_rate=float(gen.get("stt_noise_rate", DEFAULT_STT_RATE)),
            stt_log_rate=float(gen.get("stt_log_rate", 0.0)),
            paraphrase_enabled=bool(gen.get("paraphrase_enabled", False)),
            token_budget=int(gen.get("token_budget", DEFAULT_TOKEN_BUDGET)),
            tokenizer_model=str(tokenizer.get("model", DEFAULT_TOKENIZER)),
            schema_path=schema_path,
            near_duplicate_limit=int(gen.get("near_duplicate_limit", DEFAULT_NEAR_DUPLICATE_LIMIT)),
            max_attempts_multiplier=int(
                gen.get("max_attempts_multiplier", DEFAULT_MAX_ATTEMPTS_MULTIPLIER)
            ),
            grounding_rate=float(raw.get("grounding", {}).get("rate", 0.0)),
            discrimination_rate=float(raw.get("discrimination", {}).get("rate", 0.0)),
            bare_name_rate=float(gen.get("bare_name_rate", 0.0)),
            real_shape_rate=float(gen.get("real_shape_rate", 0.0)),
            floor_word_name_rate=float(gen.get("floor_word_name_rate", 0.0)),
            switch_spoken_as_light_rate=float(raw.get("switch_spoken_as_light", {}).get("rate", 0.0)),
            shared_word_disambig_rate=float(gen.get("shared_word_disambig_rate", 0.0)),
            appliance_plug_rate=float(gen.get("appliance_plug_rate", 0.0)),
            generic_noun_extended_rate=float(gen.get("generic_noun_extended_rate", 0.0)),
            colour_vocab_extended_rate=float(gen.get("colour_vocab_extended_rate", 0.0)),
            lamp_alias_lamps_only=bool(gen.get("lamp_alias_lamps_only", False)),
            absent_device_rate=float(gen.get("absent_device_rate", 0.0)),
            absent_device_type_share=float(gen.get("absent_device_type_share", 0.0)),
            unique_reference_rate=float(gen.get("unique_reference_rate", 0.0)),
            alias_shared_head_rate=float(gen.get("alias_shared_head_rate", 0.0)),
            clean_area_elsewhere_rate=float(gen.get("clean_area_elsewhere_rate", 0.0)),
            lock_cover_domain=bool(gen.get("lock_cover_domain", False)),
            prefix_named_timer_rate=float(gen.get("prefix_named_timer_rate", 0.0)),
            lock_light_pair_rate=float(gen.get("lock_light_pair_rate", 0.0)),
            shared_name_rate=float(gen.get("shared_name_rate", 0.0)),
            type_only_rate=float(gen.get("type_only_rate", 0.0)),
            type_only_ask_rate=float(gen.get("type_only_ask_rate", 0.0)),
            wide_lock_cover_names_rate=float(gen.get("wide_lock_cover_names_rate", 0.0)),
            area_distribution_path=area_distribution_path,
            recipe_count=int(raw.get("count", 0)),
            min_positive_per_operation=int(coverage.get("min_positive_per_operation", 1)),
            min_positive_per_tool=int(coverage.get("min_positive_per_tool", 1)),
            max_absence_rate=float(coverage.get("max_absence_rate", 0.10)),
            min_behavior_share=float(coverage.get("min_behavior_share", 0.005)),
            get_datetime_positive_min=int(coverage.get("get_datetime_positive_min", 1)),
            real_home_path=real_home_path,
            real_home_rate=float(real.get("rate", 0.0)),
            real_home_entity_cap=int(real.get("entity_cap", 0)),
            synthetic_only=bool(gen.get("synthetic_only", True)),
            wording_pile=wording_pile,
            pair_rates={str(k): float(v) for k, v in (raw.get("pairs") or {}).items()},
            ordinary_ops=ordinary_ops,
            prompt_format=str(raw.get("prompt_format", "sayso")),
        )

    def recipe_hash(self) -> str:
        if self.recipe_path and self.recipe_path.is_file():
            return hashlib.sha256(self.recipe_path.read_bytes()).hexdigest()
        return hashlib.sha256(repr(self.to_dict()).encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        data = {
            "count": self.count,
            "seed": self.seed,
            "split": self.split,
            "output_path": str(self.output_path),
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "recipe_path": str(self.recipe_path) if self.recipe_path else None,
            "recipe_version": self.recipe_version,
            "allocations": self.allocations,
            "stt_noise_rate": self.stt_noise_rate,
            "stt_log_rate": self.stt_log_rate,
            "paraphrase_enabled": self.paraphrase_enabled,
            "token_budget": self.token_budget,
            "tokenizer_model": self.tokenizer_model,
            "schema_path": str(self.schema_path),
            "near_duplicate_limit": self.near_duplicate_limit,
            "grounding_rate": self.grounding_rate,
            "discrimination_rate": self.discrimination_rate,
            "bare_name_rate": self.bare_name_rate,
            "real_shape_rate": self.real_shape_rate,
            "switch_spoken_as_light_rate": self.switch_spoken_as_light_rate,
            "area_distribution_path": str(self.area_distribution_path)
            if self.area_distribution_path
            else None,
            "min_positive_per_operation": self.min_positive_per_operation,
            "min_positive_per_tool": self.min_positive_per_tool,
            "max_absence_rate": self.max_absence_rate,
            "get_datetime_positive_min": self.get_datetime_positive_min,
            "real_home_path": str(self.real_home_path) if self.real_home_path else None,
            "real_home_rate": self.real_home_rate,
            "real_home_entity_cap": self.real_home_entity_cap,
            "synthetic_only": self.synthetic_only,
        }
        if self.wording_pile is not None:
            data["wording_pile"] = {
                "path": str(self.wording_pile["path"]),
                "sha256": self.wording_pile["sha256"],
                "share": self.wording_pile["share"],
            }
        if self.pair_rates:
            data["pair_rates"] = self.pair_rates
        if self.shared_word_disambig_rate:
            data["shared_word_disambig_rate"] = self.shared_word_disambig_rate
        if self.appliance_plug_rate:
            data["appliance_plug_rate"] = self.appliance_plug_rate
        if self.generic_noun_extended_rate:
            data["generic_noun_extended_rate"] = self.generic_noun_extended_rate
        if self.colour_vocab_extended_rate:
            data["colour_vocab_extended_rate"] = self.colour_vocab_extended_rate
        if self.lamp_alias_lamps_only:
            data["lamp_alias_lamps_only"] = True
        if self.absent_device_rate:
            data["absent_device_rate"] = self.absent_device_rate
        if self.absent_device_type_share:
            data["absent_device_type_share"] = self.absent_device_type_share
        if self.unique_reference_rate:
            data["unique_reference_rate"] = self.unique_reference_rate
        if self.floor_word_name_rate:
            data["floor_word_name_rate"] = self.floor_word_name_rate
        if self.alias_shared_head_rate:
            data["alias_shared_head_rate"] = self.alias_shared_head_rate
        if self.clean_area_elsewhere_rate:
            data["clean_area_elsewhere_rate"] = self.clean_area_elsewhere_rate
        if self.lock_cover_domain:
            data["lock_cover_domain"] = True
        if self.prefix_named_timer_rate:
            data["prefix_named_timer_rate"] = self.prefix_named_timer_rate
        if self.lock_light_pair_rate:
            data["lock_light_pair_rate"] = self.lock_light_pair_rate
        if self.shared_name_rate:
            data["shared_name_rate"] = self.shared_name_rate
        if self.type_only_rate:
            data["type_only_rate"] = self.type_only_rate
        if self.type_only_ask_rate:
            data["type_only_ask_rate"] = self.type_only_ask_rate
        if self.wide_lock_cover_names_rate:
            data["wide_lock_cover_names_rate"] = self.wide_lock_cover_names_rate
        if self.ordinary_ops:
            data["ordinary_ops"] = [f"{cap}.{op}" for cap, op in self.ordinary_ops]
        if self.prompt_format != "sayso":
            data["prompt_format"] = self.prompt_format
        return data
