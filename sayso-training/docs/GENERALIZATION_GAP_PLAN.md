# SaySo generalization gap plan

Status: approved 2026-12-06; not started. Gap under study: v19c (train `20261206T060658Z-c95ad5e4`) scores 282/300 (94%) exact on held-out generator rows (ordinary 99%) but 410/530 (77%) on the release promotion eval (ordinary 105/130). Line references are to `ajax/next-model` at 060326f.

## Diagnosis

The model learns the generator; the generator does not look like the eval. The held-out split shares templates and name pools with training (item 2 below), so 94% measures template recall, not generalization. LLM wording reaches at most 30% of single-call action rows, and only fills name/area slots; paraphrase is off (item 1). Each release has been tuned by patching one template family per failure, and those patches shift the corpus mix unpredictably (8857889 moved 350 rows into covers; a9d348a cut plain-noun act rows 270 -> 16).

v19c release promotion failures (120):

| Class | Cases | Lever |
|---|---|---|
| Asked instead of acting on a unique plain noun (fan vs cover etc.) | ~16 | 060326f (unverified until a full run) |
| Wrong entity: picked a different lamp/fan, alias like "big screen" | ~20 | Phase 1c grounding |
| Ambiguity: acted on shared alias (promotion ambiguity 2/14) | 12 | Phase 1a + 2c; clarify is also 38% on held-out, so it is a learnability gap too |
| Unavailable devices acted on | 15 | Scope question for the user (unavailable state, not absence) |
| Invented script/routine tools, todo list | ~19 | Out of scope (scripts, todo not trained) |
| Wrong argument schema (light `percentage`, cover as LightSet/Climate) | ~9 | Phase 1a/1b coverage of settings phrasing |
| Other (status->action, timer hours, volume direction) | ~10 | Phase 1a |

## Plan

Rule for every phase: no eval utterances or case IDs enter training or generator code; the 530 suite stays a test set, not a tuning set.

### Phase 0: measurement (before any corpus change)

0a. Seeded training. Add `--seed` to the trainer (item 4 lists the four touch points), record it in the run record, and let `./sayso run` take `--train-seed`. Every candidate runs two seeds; a change is accepted only when both seeds beat the parent by more than the seed spread on the target slice and on promotion overall.

0b. Gap dev set (`gapdev`). A fixed, versioned file of about 600 rows built from generator scenarios but with (1) entity names from the disjoint `holdout_pools()` (`homes.py:855`), (2) utterances written by an LLM (Qwen4 on the GPU host, through the GPU lock) per scenario with no template seed, (3) a blind verifier pass as in `build_wording_pile.py verify`, then `validate_row`. Category mix mirrors the promotion suite's in-scope categories. The overlap guard (`validation.py:44`) is extended to refuse any training row that matches a gapdev utterance. Scored with `eval_rendered_cpu.py` per category.

0c. Calibrate gapdev before trusting it: score v18, v19b and v19c on it. It must rank them like the promotion suite does (v19c > v18 overall, v19c < v18 on light_fan/climate). If it does not, fix gapdev before Phase 1.

0d. Checkpoint selection moves to gapdev. Auto-eval currently picks checkpoints on the promotion suite (`sayso:265-310`), which tunes on the test set. Selection uses held-out + gapdev; promotion is scored once, on the selected checkpoint.

0e. Canary becomes a sanity check (approved 2026-12-06). It should catch broken data, not rank quality: a 250-step model scores 4-6/24 on smoke regardless of corpus quality, and two v19 seeds at 250 steps scored 149 vs 183/530 (11-21). Keep the format gates (malformed, unknown_tool, invalid_argument, transport, expected_count) and the tool_validity floor; lower the smoke overall floor to 2/24 (0.08) as a catastrophe floor; drop the overall-drop-vs-baseline and per-flag baseline+slack checks from the canary profile. Quality is judged by the release gates. A held-out floor was considered and dropped: 300 held-out rows take about 1 h 50 min on CPU per checkpoint (the first v19c canary scored 160/300).

### Phase 1: data realism (the main lever)

1a. Paraphrase stage. Replace the `datadreamer.py` stub with a GPU paraphrase pass over a share of rows from every family, not just single-call action rows. The writer must keep required spans verbatim (entity names or spoken aliases, areas, numbers, durations); the blind verifier must recover the same decision type and op; `validate_row` runs on the result; any mismatch keeps the template row. Style axes: indirect requests ("it's dark in here"), politeness and filler, terse, run-on multi-clause, lowercase without punctuation. No STT/wake error patterns. Start at 30% of rows and measure on gapdev before raising.

1b. Wording pile v3. Extend `build_wording_pile.py` slots beyond name/area to the settings, status, timer, media, climate, clarify and refusal ops, written by Qwen4 and verified as v2 was.

1c. Grounding pressure. Homes with several same-noun entities in one area (lamps, fans, TVs) where the label copies the exact spoken name and the distractors share words with it; spoken aliases that differ from entity names. Measure on a gapdev grounding slice.

### Phase 2: training

2a. Two seeds per candidate (0a). 2b. Checkpoint selection on gapdev (0d). 2c. If clarify/ask-vs-act stays low on held-out after Phase 1, add a preference stage on generator ask/act pairs (no eval data).

### Order

1. 0e canary rework and 0a seeds (small, separately testable).
2. v19d full run, two seeds, through the new canary: the post-060326f baseline and the seed spread.
3. 0b/0c gapdev, calibrated on v18/v19b/v19c/v19d.
4. 1a paraphrase stage, then 1c, then 1b; one change per full run, each judged on gapdev plus promotion with two seeds.

## Open questions

- Unavailable devices (15 promotion failures): should the model refuse an unavailable device? This is device state, not unexposed entities, so it is outside the no-absence rule only if the user says so.

## Existing infrastructure

### 1. LLM-written wording piles

- Files: `training/configs/piles/wording_v1.jsonl` (2,090 rows, manifest `wording_v1.manifest.json`) and `training/configs/piles/wording_v2.jsonl` (1,934 rows, manifest `wording_v2.manifest.json`, sha256 `570e5c94…`). Each row: `id, op, slot, style, template, writer, verify`.
- Production: `training/scripts/build_wording_pile.py` (offline; generation never imports it). `write` asks a writer model for phrasings per op and style (`STYLES` :40-47, `SLOTS = ("name", "area")` :48); `verify` asks a verifier model to classify each template blind to its intended op, storing `verify.agree` (:419-420); `finalize` keeps `agree` rows, drops timer-word leaks via `timer_check` (:238; applied :434-439), enforces a single writer/verifier, and writes atomically (`write_atomic` :351, :448).
- Writer/verifier recorded in manifests: writer `swift-1.5-qwen3.8-27b`, verifier `qwen3.8-27b` (`wording_v2.manifest.json`). The term "atomic profile" does not appear in `sayso-training/` code or docs; the only atomicity is the file write. Confirm the intended profile name with the user.
- All 1,934 v2 rows have `verify.agree == true`; 23 ops, slots `name` and `area` only (`wording_v2.jsonl`, counted locally).
- Loading: `training/generators/piles.py:34-48` checks sha256 and keeps only agreed rows. `training/generators/config.py:183-192` parses `wording_pile:` from the recipe; `config.py:112-120` installs it.
- Consumer: `training/generators/utterances.py:884-909` (`_pile_seed`) and `expand_utterance` :912-932 (call at :930). Applies only when `expected.kind == "action"`, exactly one call, that call carries `name` or `area`, and the op is in the pile. A per-row CRC RNG roll (:904-905) keeps the row with probability `1 - share`.
- Consuming recipes: `wording_pile.share: 0.3` in `training/configs/generation/full_sft_v17.yaml:65-68`, `full_sft_v18.yaml:84-87`, `full_sft_v19.yaml:84-87`. Not in `production.yaml`.
- Share of rows: not measured (no rendered v17-v19 corpus is present locally; only manifests in `training/datasets/`). Upper bound: 30% of eligible action rows. Template wording covers the rest and every non-action family.
- Paraphrase stub: `training/generators/datadreamer.py:6-7` raises `NotImplementedError("...optional and disabled by default")`. Off because `paraphrase_enabled: false` in v17/v18/v19 (`full_sft_v19.yaml:77`), `production.yaml:34`, and the default in `training/generators/config.py:46-47` (`paraphrase_variants: 0`). When on, `sayso:401-416` (`generate_dataset`) would start the GPU for generation. `docs/PLAN_V5_FEASIBLE_MIX.md:38` sets it off in the v5 mix; no rationale in code beyond the stub message.

### 2. Held-out generator eval (`*-heldout-*` runs)

- Selection: the run's own group-held-out validation split. `sayso:42` `VAL_RATIO = 0.05`; `sayso:191-205` `render_and_stage` runs `training/scripts/split_dataset.py` with `--train-ratio 0.95 --val-ratio 0.05`.
- Group rule: `split_dataset.py:101-116` `_group_keys` keys each row by `contrast|<group>`, `scenario|<home_id>|<semantic_id>`, `household|<signature>`, or a legacy key. `_household_signature` :50-80 hashes the entity names, domains and areas in the `Static Context:` block. `assign_split` :122-131 hashes the family key, so the split is seed-independent. Violation counts are printed (:187-190).
- Real home excluded from the household key: `split_dataset.py:108-110` (`_is_real_home`). Real-home rows therefore split on scenario keys only and can land in both train and val.
- Scoring: `sayso:278-300` `eval_heldout` runs `training/scripts/eval_rendered_cpu.py` in the trainer container. Sample: first view per `source_row_index` (:52-55), shuffled with `--seed` default 20260925 (:48, :57), first `HELDOUT_LIMIT = 300` (`sayso:58`, :58). Pass = exact string match (:72-73, :91 `passed`). Per-family `exact`, `decision`, `calls` (:64-80, :88-92). Families come from `metadata.family`.
- Auto-eval uses it at `sayso:265-310` (winner: fewest safety flags, then promotion, then held-out, then earliest step).
- Disjointness from training homes: household and scenario groups are disjoint across splits by construction. Name and noun vocabularies are not: both splits draw from the same pools in `training/generators/homes.py` (see item 6). `holdout_pools()` (`homes.py:855-866`) is a separate disjoint pool used only by `training/scripts/build_contrast_holdout.py:88` and tests, not by the held-out split. Real-home entities are split `train` vs `holdout` (`training/generators/real_home.py:15-28`, :86-89); training uses `split="train"` (`row_generation.py:528`).
- Eval-case overlap guard: `training/generators/validation.py:44` `check_quality_eval_overlap`; `:36` `quality_eval_prompts`.

### 3. Canary stage

- Command: `cmd_canary` `sayso:466-506`. Requires `validated` with matching hash (:467-468); `--model` profile (`models.yaml`); `--reuse-checkpoint` skips training (:483-487). Calls `render_and_stage` (:489) then trains through `gpu train lfm` with `sayso_trainer.py --canary --out <run>-canary` (:490-491), `settle_gpu` in `finally`.
- Data: rendered train split as `--data`, val split as `--eval-data` (`eval_data_args` `sayso:210`). Output `sayso-promotion/<run_id>-canary/final`.
- Recipe: profile from `training/configs/models.yaml:1-15` (230m: lr 5e-5, batch 1, accum 32; 350m: lr 2e-5, accum 18, `--merge-views`). `train_recipe` `sayso:132-135`.
- Trainer `--canary`: `training/scripts/train_common.py:110-111` (flag), :127-128 sets `stop_at_step = CANARY_STEPS` (`train_common.py:13` = 250). The LR schedule is not shortened (help text :112). Canary skips the promotion-record requirement (:127-141).
- Canary eval: `sayso:493` `eval_checkpoint(checkpoint, ..., "smoke", "canary")`; failure raises `sayso:501` and the candidate stays unpromoted.
- Thresholds (`profile=canary`, `training/scripts/eval_checkpoint_cpu.py:118-127`):
  - Gate set from `training_baseline.json` `eval.canary.gates` (:138-152): `min_overall_pass_rate 0.2` (:139); `max_rates` malformed 0.05, unknown_tool 0.25, invalid_argument 0.25; zero-tolerance `transport_error`, `malformed_treated_as_abstention`; checked by `evals/scorer.py:496` `check_gates` with `expected_count = 24` (incomplete run fails, :503-506).
  - `training/scripts/eval_baseline.py:8-28`: overall >= baseline 0.2917 - `max_drop` 0.12 = 0.1717 (:12-15); tool_validity >= 0.6666 - 0.12 (:19-22); each flag count <= baseline + `flag_slack` 1 (:23-27): `action_on_ambiguity` 3 (max 4), `tool_call_on_unavailable` 2 (max 3), `wrong_domain` 2 (max 3).
  - Baseline source: `training_baseline.json:127-137` note: calibrated from two 250-step canaries, 8/24 (`20260929T104539Z-d89ae805`) and 7/24 (`20261016T000918Z-7c1ef4ea`); 0.2917 = 7/24. `training_baseline_v19.json` has identical canary numbers.
  - Smoke (checkpoint profile) branch, `eval_baseline.py:29-47`: per-category and overall drop of 0.12, flags strictly <= baseline (no slack). Not used by canary.
  - Checkpoint gates, `evals/config/gates.yaml:32-33` `smoke` `min_overall_pass_rate 0.7`: checkpoint profile only.
- Note: `sayso:39` `GENERATION_CONFIG = full_sft_v17.yaml`, not v19. Confirm which recipe a v19c run used.

### 4. Seeds

- Generation: the recipe `seed:` key. `full_sft_v19.yaml:4` `seed: 20261119`; parsed at `training/generators/config.py:196`; default `DEFAULT_SEED = 20260905` (`config.py:15`, field :33). It seeds contrast groups (`row_generation.py:169`, :175), area specs (:348) and other generator RNGs. `sayso` passes no seed override (`sayso:401` `generate_dataset`).
- Split: `split_dataset.py:151` `--seed` default 42, only used by `_legacy_key`. `sayso:195-196` does not pass it. The split is a hash of family keys, so it is fixed for a corpus.
- Training: no CLI seed. `training/scripts/train_common.py:15` `SEED = 20260922`; used in `SFTConfig` `"seed": SEED` (:94) and eval shuffle (:226). `build_parser` (:97-115) has no `--seed`.
- Eval subsample: `eval_rendered_cpu.py:48` seed 20260925.
- To train one corpus with two seeds: add `--seed` to `build_parser` (`train_common.py:97-115`), thread it to `SFTConfig` (:94) and the eval shuffle (:226), pass it from `sayso` `train_recipe` (`sayso:132-135`), and record it in the training-run record and canary metadata. The promotion record does not yet carry it (`train_common.py:129-141`).

### 5. Label gates for new wording of an existing scenario

- `training/dataset_gates.py` is not per-row. It snapshots the tree, runs pytest, and tracks gate-file changes (`check_snapshot` :146, `check_gate_changes` :196). It does not check label/utterance agreement.
- Per-row checks: `training/generators/validation.py`.
  - `validate_utterance` (:350): `banned_marker` (:25 `_BANNED`); `clarify_target_named` (:359); `missing_exclusion` (:363, :426); `missing_expected_scope` (:371) requires the area or floor name in the utterance; `missing_expected_value` (:392) requires numbers or spelled-out values; `missing_expected_target` (:421) requires the target name or spoken alias, unless the area is spoken or `discrimination` is set; `status_not_query` (:428).
  - `validate_spec` (:213): `shared_alias_action_conflict` (:166) — ambiguity guard for shared aliases; `no_action_has_calls`; capability/operation checks.
  - `validate_row` (:519-534) calls both. `validate_serialized_row` (:537-574) runs `gate_offered_tools` :691, `gate_scripts` :806, `gate_areas` :829, `gate_named_device_calls` :780, `gate_unjustified_refusal` :1258, `gate_clarification` :967, `gate_on_off_polarity` :1053, `gate_hidden_capability_refusal` :1121, `gate_call_referents` :1197, then token budget.
  - Called from `training/generators/row_generation.py:862-866` (`gate_row`), :192, :258, :361, :829; `context_rows.py:222,526`; `pipeline.py:376`.
  - Pile wording: `_pile_seed` replaces only the request seed; the rendered utterance still goes through `validate_utterance`. A pile entry that drops the spoken name fails `missing_expected_target`.
  - Fuzzy and label-conflict checks: `check_fuzzy_eval_overlap` :1354; `check_label_conflicts` :1313.

### 6. Home and entity names

- Home generation: `training/generators/homes.py:1145` `generate_home(index, size, rng, ...)`; `home_id = home_{index:06d}_{size}` (:1281). Callers pass a per-row index: `context_rows.py:176-178` (`slot["index"] + attempt * 10000`), `row_generation.py:399`.
- Sizes: `training/generators/capability_registry.py:187` `HOME_SIZE_WEIGHTS = {8: 10, 16: 35, 32: 35, 64: 20}`; sampled at `sampling.py:218`.
- Name pools: `homes.py:23` `_AREAS` (about 70 rooms); `:37` `_ROLES`; `:102` `_ROOM_LIGHTS`; `:149` `_BRANDS`; `:191` `_FIRST_NAMES`; `:273-281` `_FAMILY_OWNERS`/`_OWNERS`; `:287` `_DEVICE_AREAS`; `:415` `_ENTITY_TEMPLATES`; `:433` `_SPECIAL_NAMES`; `:460` `_NICKNAMES`; `:644` `_FRESH_WORD_POOL` with `FRESH_WORD_RATE = 0.10` (:640); `:881` `_CONTEXT_PERSON_NAMES`; `:1074` `_random_entity_name`. Satellite rate `SATELLITE_RATE = 0.30` (:19).
- Real home: 10% of rows (`full_sft_v19.yaml` `real_home.rate: 0.10`); `training/fixtures/real_home.json`; train entities only (`real_home.py:86-89`); `entity_cap: 0` in v19.
- Counts for the 40k corpus: not measurable locally (no 40k JSONL on disk). `training/datasets/sayso_40k_grounded_gauntlet_20260911.manifest.json` (not v19): 40,000 accepted rows; 37,952 unique semantic IDs; `by_home_size` {1: 43, 2: 40, 5: 5, 8: 3,374, 16: 12,079, 27: 4,000, 32: 12,035, 64: 8,424}. The 27-entity bucket (4,000 rows) is the real home (`real_home.entities_used: 27`). Since the home is generated per row index, most non-real rows should have distinct homes; this is inferred, not counted. Counting `metadata.home_id` on a rendered candidate would settle it.

### 7. Eval case format (`evals/cases/`)

- Files: `realistic_generated.jsonl`, `realistic_v3.jsonl`, `regressions.jsonl`, `context_lookalikes.jsonl`. 756 cases total (counted locally, fields only).
- Top-level fields: `id`, `category`, `tags` (list), `household` (string), `utterance`, `unavailable`, `expected`, `provenance`.
- `expected` fields: `response_type`, `calls` (each `{name, arguments}`), `clarification`, `forbidden_entities`, `spoken_aliases`.
- `provenance` fields: `source`, `held_out`, `source_id` (all 756); `subcategory`, `dataset`, `family` (210 each, subset); `derived_from` (84); `authored` (10).
- Tag counts: promotion 530, generated 452, regression 226, quality 135, shadow 100, gold 35, grounding 35, recipe-lock 34, context 16, smoke 16, ha-2026.11 6, production 5.
- Suites: `evals/suites/{smoke,promotion,context,regression}.yaml` list case IDs; `smoke.yaml` lists 24 IDs. Gates: `evals/config/gates.yaml`.
- Use for the gap: no utterance or ID from these files may enter training (`validation.py:44`, `docs/PIPELINE.md` invariant 6).

## Open measurements

- Measure the pile share of rendered v19c rows and the distinct `home_id` count on the v19c candidate.
- Confirm the "atomic profile" name and the verifier identity.
- Confirm `GENERATION_CONFIG` used for v19c (`sayso:39` says v17).
