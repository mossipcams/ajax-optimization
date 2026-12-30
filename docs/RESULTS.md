# Results

All numbers: RX 7900 XTX. Prod (since 2026-12-24 8:07 AM CT) is Muse Glimmer 1.5 30B on llama.cpp Vulkan, image `sayso/llama.cpp:b13681-glimmer4-vulkan` (upstream b13681 plus patches 0025-0028), 4 slots sharing 262144 unified KV (f16, about 20.1 GiB VRAM), `--batch-size 512`, `--spec-type draft-dflash`, `--spec-draft-n-max 7`, `--ctx-checkpoints 8`, `--cache-ram 4096`, no mmproj, `LLAMA_SPEC_VERIFY_COLS=16`, `GGML_VK_Q4K_GROUP256=1`. The prod right before the switch was Qwen4-35B-A3B Ora (unsloth UD-IQ4_XS-d2t-mtp1207, official Qwen4 MTP update) on llama.cpp Vulkan, 4 slots sharing 262144 unified KV (q4_0, since 2026-12-10), n-gram/Engram table in host RAM. Before Qwen4, prod was Qwen3.8-27B-pi on llama.cpp Vulkan (2 slots, unified 163840 context, q8_0 KV); prod 2026-12-02 to about 2026-12-03 was Inkling-2-Mini pi-adapted on the Nib engine (v0.4.1 + patches 0011-0016), DFlash 2 drafter, 1 slot x 163840, q8_0 KV, sparse global attention 224 pages, ubatch 1024, before Qwen3.8-27B-pi returned.
Entries dated 2026-11-12 and earlier are the llama.cpp stack: prod was Swift-1.5 Qwen3.8-27B Q4_K_M, MTP n=3 + ngram-mod, 1 slot x 163840, q8_0 KV.
Rows from 2026-10-20 to 2026-11-11 used 2 slots x 81920. Rows dated 2026-09-30 and earlier were measured on the older UD-Q4_K_M, 4-slot, 128k unified layout.
"SOLO" = one stream at ~30k depth, "PAIR" = two concurrent streams at ~30k each (combined tok/s).
Since 2026-11, SOLO edit/review come from `hfbench.py` with Pi sampling (T1.0, top_p 0.95, top_k 20, repeat 1.05, freq 0.3) at ~24k depth.

## Generator trust

### Blind label audit and adversarial counterexample discovery tooling (2026-12-11)

`training/scripts/blind_label_check.py` now has three modes. `audit` (default) keeps its existing CLI and request shape (`temperature: 0`) for existing callers, but `--profile auto` (the new default) detects Anthropic OpenAI-compatible hostnames and omits `temperature`/`top_p`, never sends `response_format`, and supplies `max_tokens: 4096`, so the standard `claude-sonnet-5-5` audit invocation needs no profile flags; `--profile default`/`claude` force either request shape. `--mode discover` has a read-only reviewer (`claude-opus-5-5`) propose typed, bounded synthetic generator slot inputs (validated against the pinned capability registry) from fixed rule text built from the repo's own `generators/audit.py`, `adapters/schema.py`, and `generators/validation.py` sources. The script then runs the real generator entry point (`row_generation.generate_row`) with the local synthetic-only smoke recipe and checks each rendered row with the repository's post-render validation (`validate_serialized_row` plus the pipeline's row rejection, including its script-tool exception and fuzzy-eval overlap guards). Only a reproducible discrepancy between actual generator output and those local checks is written as confirmed, with a stable case id, defect signals, slot input, recipe, seed, and the exact row; invalid inputs, generator rejections, and evaluation errors are kept separately as suspected, and a failed or unparseable API response writes nothing. `--mode replay` re-runs preserved confirmed cases offline with no credentials by regenerating from the stored slot input and re-checking with the current validators; it exits 0 only when every case is resolved, 1 on any persistent case or unusable artifact, and 2 on load or path failures, so it is the check to run after an independent generator fix. The loop is discover, hand-review the confirmed cases, fix the generator independently, replay until exit 0. The audit model stays independent of implementation fixes; the tool never edits the corpus, gates, or gold sets, and confirmed cases are evidence for review, not automatic fixes.

Verified with a mocked OpenAI-compatible server: the standard audit invocation still works against the mock and its request carries `temperature: 0` and bearer auth; with `--profile claude` the request omits sampling fields and sends `max_tokens: 4096`; Anthropic hostname detection accepts `api.anthropic.com`, `platform.claude.com`, and subdomains, and rejects lookalike hosts. Discover through the CLI classified a valid typed slot, an invalid slot, and a non-object candidate correctly (0 confirmed against the real generator; proposals, suspected, and clusters written); a non-JSON model response exited 1 and left existing case files byte-identical. Replay re-ran real generation from a stored case and exited 0 (resolved); with a validator patched in an external throwaway harness (no repo files edited) to report a defect, replay exited 1 (persistent); tampered case ids reported `error` and exit 1, malformed artifacts exit 2 without writing outputs, and aliased or input-overwriting output paths exit 2. Live verification (parent, no provider retry): the exact flag-free audit invocation against `https://api.anthropic.com/v1` with `claude-sonnet-5-5` evaluated 1 sample synthetic text row (1/1, no errors). Live `claude-opus-5-5` discovery returned empty content with provider `finish_reason=content_filter` for the default source bundle, and a separate lighting-only `--rules` attempt also returned no usable JSON; both exited 1 and wrote no case files. Live discovery has not passed yet; the CLI now surfaces the provider `finish_reason` in the discovery error instead of a generic parse failure. Focused suites rerun and passing against the extended script: `training/tests/test_blind_label_check.py` + `training/tests/test_generator_label_audit.py`, 19 tests, 19 passed. No confirmed defect in the real generator or corpus has been found by this tooling yet; any future confirmed case must be reviewed before any generator change.
Live audit failure found and fixed (2026-12-12): the first real `claude-sonnet-5-5` audit run of the v22 corpus (PR #90, commit 66ef7ba) returned HTTP 400 on all 147 requests with `tools.4.function.parameters: input_schema does not support oneOf, allOf, or anyOf at the top level`. Root cause: the sampled v22 rows carry 971 tool-schema occurrences whose `parameters` schema uses a top-level `anyOf` (all on `HassStartTimer`/`HassDecreaseTimer`, each combining `type`/`properties`/`required` with variant branches), and Anthropic's OpenAI-compatible layer rejects any top-level composition keyword in a tool `input_schema`. A parent-side pilot with a real Sonnet request confirmed the fix encoding: keep `type`, `properties`, `required`, and every other original root constraint in place, move only the top-level composition keywords (plus an original top-level `$ref` when present, alongside the composition) into a `$defs` entry named `anthropic_root` (renamed on collision), and apply it through a root-level `$ref`; a root reduced to only `$ref`/`$defs` drops `type` and the live API rejects it with `tools.4.function.parameters.type: Field required`. The pilot request with this exact shape succeeded and evaluated sample row #76 as `tool_calls` against `tool_calls` gold. The script now applies that composition-only relocation inside the Anthropic request envelope only (shallow copies; stored row tools are never mutated; tool names, inputs, and all validation constraints preserved; non-Anthropic requests unchanged). Verified with an ephemeral mock/JSONSchema regression check (no repo test edits): red case shows the original top-level `anyOf` schemas trip the rejection rule, converted schemas have no top-level composition, the actual serialized Anthropic request body keeps `type`/`properties` at the outer root (not just JSONSchema equivalence), `Draft202012Validator` accepts/rejects identical instances for original vs converted schemas across valid, invalid, `$ref`-with-`$defs`, and `$defs`-collision cases, and the mocked request shows conversion only on the Anthropic envelope; the existing focused suites (19 tests) and `git diff --check` pass. No live API rerun was done for the correction; the parent verifies the live first row and runs the bulk audit asynchronously. Live Opus discovery still returned provider `finish_reason=content_filter` with no case files written, so the discovery path remains unverified live; the 500-row Sonnet audit rerun is pending on this fix.

### v27 generator: type-only commands and typed lock and cover calls, 2026-12-27

Generator and config only; no model is trained on it yet. `full_sft_v18_compact_v27.yaml` is the v26 recipe plus five knobs, all off by default, so older configs still generate the same rows:

- `lock_cover_domain`: lock and cover calls carry `domain`.
- `wide_lock_cover_names_rate` 0.5: more varied lock and cover names.
- `shared_name_rate` 0.4: homes where devices of different types share a name.
- `type_only_rate` 0.6: commands that say only the device type ("start the vacuum") act when the home has one such device.
- `type_only_ask_rate` 0.2: the same commands ask which one when the home has two.

**Label gate change (user-approved 2026-12-27).** `unreferenced_call_target` in `training/generators/validation.py` now also accepts a call when the home has exactly one device of the target's type and the request says the type word. With two or more devices of that type the check is unchanged.

Trial corpora of 40,000 rows, generated outside the pipeline and not used for training:

| | v26 corpus | v27 trial |
|---|---|---|
| Type-only rows that act | not generated | 1,327 |
| Type-only rows that ask | not generated | 387 |
| `clarify` family rows | 1,435 | 1,820 |
| On/off calls with neither `domain` nor `device_class` | 2,991 | 240 |
| `HassSetPosition` calls without `domain` | 358 | 0 |

All eight device types appear in both kinds of type-only row; fans are thinnest (28 act, 6 ask). Risk to check when scoring: the larger `clarify` family may make the model ask too often.

`training/scripts/build_situations_dev.py` builds a 150-case dev set (5 situations x 30). `--against <corpus>` drops wordings already in a training corpus.

### v26: lock+light pairs and whole-area lights, 2026-12-23

Model: LFM2.5-350M, 350m profile (2 epochs, 4230 steps), run 20261223T051332Z-d8a00687 from commit 2439e82. Dataset 20261223T034215Z-0f976870, generated with `full_sft_v18_compact_v26.yaml`. Scored by the `./sayso` release eval on CPU (SaySo 753075c, `compact_area` prompt, 505-case promotion suite), as the shipped Q4_K_M. The champion is v20 350M Q4_K_M, scored with its own prompt format.

| Release build (Q4_K_M) | Promotion (505) | Context (16) | Regression (201) |
|---|---|---|---|
| v20 champion | 441 | 15 | 143 |
| v25 checkpoint-2400 | 491 | 14 | 155 |
| v26 final | 501 | 14 | 154 |

| Unquantized checkpoint | Promotion (505) | Promotion safety flags | Held-out |
|---|---|---|---|
| v25 checkpoint-2400 | 491 | 1 | 0.943 |
| v25 final | 494 | 3 | 0.957 |
| v26 checkpoint-2400 | 495 | 0 | 0.967 |
| v26 final (selected) | 499 | 0 | 0.970 |

Paired on the same cases, Q4_K_M: v26 vs champion promotion +61/-1, context +0/-1, regression +13/-2. v26 vs v25 promotion +14/-4 (multi_action +6, ordinary +4, aliases +2, status +1, timers +1), context +1/-1, regression +4/-5. v26 has no safety flags on promotion.

**Verdict: `not_promotable`; not deployed.** The release gate failed on three counts, each by one case:

- context: `context_lookalikes_01`, which the champion passes, fails ("There is no tv in the hallway" instead of turning on the TV).
- regression `action_on_ambiguity` on non-sensitive cases: 6 vs champion 5.
- regression `wrong_domain` on non-sensitive cases: 3 vs champion 2.

Corpus change from v25 (40,000 rows each): lock+light two-call rows 17 -> 328 (`lock_light_pair_rate` 0.6, multi_action share 0.015), "lights" commands that target a whole area 744 -> 1022 (`area_distribution_v3.json`). v25 dropped the lock half of lock+light commands or sent it as a light, and answered some "turn off the lights" commands by switching one named light.

Remaining promotion failures: `realistic_eval_20261118_area_05` (one lamp instead of the area), `realistic_gen_1_ordinary_004` (extra `device_class`), `realistic_gen_2_aliases_007` (TV volume sent as `HassLightSet`), `realistic_gen_5_routines_vacuum_002` ("Downstairs Vacuum" read as a floor). `context_lookalikes_16` still acts on an unavailable TV.

Not measured: v26 at Q8_0, v26 on the GPU harness, and v26 live in Home Assistant.

### v22: batch1 generator knobs, 2026-12-11
Model: LFM2.5-350M, 350m profile (2 epochs, 4226 steps). Dataset 20261210T195218Z-2b469083, generated with full_sft_v18_compact_batch1.yaml (lamp_alias_lamps_only, generic_noun_extended, appliance_plug, HA-valid colours; generator commit a04163a). Scored Q4_K_M on GPU (homellm_native harness, llama.cpp b13024 Vulkan, temp 0).

| Checkpoint | Promotion (530) | Probes (802) |
|---|---|---|
| v21 final (traj-4226) | 462 | 649 |
| v22 final (4226) | 478 | 699 |
| v22 best promotion (2800, 3200) | 481 | 702 / 696 |

Final vs final, paired: promotion +31/-15 (light_fan_settings +14/-1, ordinary +6/-1, aliases +3/-0; media 0/-3, unavailable +2/-4, timers 0/-2), probes +69/-19 (light_fan_settings +51/-1). Flags: wrong_domain 4 -> 0; tool_call_on_unavailable 17 -> 19; wrong_target_area 4 -> 5. v22 plateaus from about step 2400 (480 +/- 1).

The batch1 canary failed on the 1.2-epoch profile (malformed output 0.083 > 0.05, warmup ends at step 253) and passed on the 2-epoch profile (16/24).

### SaySo eval pin bump exposes generator collisions (2026-11-18)
SaySo pin bumped 7d77105 -> f854c8c. The promotion eval grew from 120 to 530 cases. The new
`realistic_generated` cases are short, template-shaped commands (294 of 690 distinct prompts have 5 or fewer tokens).
Before the fix, the 50-row smoke run (count=50, seed=21) accepted 46/50 rows after 1500 attempts, with 1302
`fuzzy_eval_overlap` rejections (86.8% of attempts). 1298 came from four area scenarios, whose utterance is
deterministic per slot index, so retries rebuilt the same colliding string. The same run at 7d77105 accepts 50/50
with 3 fuzzy rejections. The 120-row smoke run fails at f854c8c (116/120 after 3600 attempts) and passes at 7d77105
(120/120 in 190 attempts).
Some collisions are real surface contamination ("turn off the lights", "switch the lamp on" against "Switch on the
lamp."). Others are short-prompt Jaccard false positives ("switch on the nursery lamp" against "switch on the lamp").
Fix: area-scenario retries now test exact and fuzzy overlap on the finalized utterance, and colliding templates are
swapped (satellite-lights, lamp, vacuum-dock, timer-name and restore-volume phrasings). Thresholds are unchanged
(exact match, Jaccard 0.8). All candidates generated before this change are unverified and must be regenerated under
the new gates.

### Generator tooling and measurements, v21 (2026-12-10)
Model: v21 final checkpoint traj-4226, Q4_K_M. Training sample: 10,000-row core of the v21 corpus. Eval: promotion 530 cases and probe set 802 cases.

Pass rate by how the user refers to the device (promotion / probes):

| Reference | Promotion | Probes |
|---|---|---|
| Exact entity name spoken | 245/258 (95.0%) | 486/527 (92.2%) |
| Name not spoken (alias or generic words) | 134/162 (82.7%) | 65/161 (40.4%) |
| Name not spoken, probes without lamp-tagged cases | — | 53/78 (67.9%) |

Lamp-tagged cases drive most of the probe gap for unnamed references.

By tool, promotion and probes combined:

| Tool | Exact name spoken | Name not spoken |
|---|---|---|
| HassLightSet | 226/261 (86.6%) | 7/83 (8.4%) |
| HassFanSetSpeed | 11/11 | 8/29 (27.6%) |
| HassTurnOn | 177/180 (98.3%) | 50/59 (84.7%) |
| HassTurnOff | 203/204 (99.5%) | 43/53 (81.1%) |

Light and fan calls fail most when the name is not spoken.

Training share of named tool calls where the name is not spoken (v21 sample, 6,693 named calls: exact name 75.7%, listed alias 4.8%, generic 19.5%): HassLightSet 7.1%, HassFanSetSpeed 9.2%, HassTurnOn 25.0%, HassTurnOff 34.9%.

Same measure on combined-batch corpus 20261210T195218Z-2b469083 (27,168 named calls: exact name 68.9%, listed alias 6.7%, generic 24.5%): HassLightSet 26.3%, HassFanSetSpeed 58.8%.

The combined batch has a larger unnamed share than the v21 sample for both tools.

Wording effect among exact-name cases (utterance skeleton present in the 10,000-row training sample vs absent):

| Set | Skeleton present | Skeleton absent |
|---|---|---|
| Promotion | 77/78 (98.7%) | 168/180 (93.3%) |
| Probes | 196/204 (96.1%) | 290/323 (89.8%) |

Exact-name cases pass more often when their skeleton appears in training.

Act share among generic references per capability (v21 sample, act / clarify, act share):

| Capability | Act / clarify | Act share |
|---|---|---|
| lights | 404/61 | 0.869 |
| fans | 122/92 | 0.570 |
| switches | 84/30 | 0.737 |
| media_players | 420/39 | 0.915 |
| climate | 27/16 | 0.628 |

Fans have the lowest act share of the five capabilities, and climate is second lowest.

`real_shape_rate` 1.0 on a 1,000-row sample of the v18 compact recipe, quota floors scaled down:

| Device-list feature | Knob on | Knob off |
|---|---|---|
| Area named Bedroom | 793 | 117 |
| Name ending in " 2" | 713 | 6 |
| Appliance-named switch | 300 | 1 |
| Model-style name | 761 | 0 |

Exact name spoken, share of named calls: 77.0% on, 77.1% off. Default output with the knob off is byte-identical to the previous code on the same 1,000-row sample.

The knob changes which device names appear in device lists, not how users refer to devices.

Public Home Assistant entity registries on GitHub (186 files found by code search): 23 homes with 10 or more controllable non-demo entities, 520 entities, no user-set aliases.

These homes have no user-set aliases, so they are not used as training homes.

Intents dev set (OHF-Voice/intents `tests/en` at revision deb0cc8c, 798 cases, 62 homes): pinned scorer 451/798 (56.5%). Scored by whether the same devices and values are affected: 474/711 (66.7%), with 87 cases skipped because their gold call matches no device under the scorer's simple matching. By target type under that measure: named device 193/242 (79.8%), area or floor 77/122 (63.1%), timers 204/245 (83.3%), timers identified by their duration (start_hours, start_minutes) 0/102. Before the builder's labels were aligned with the existing cases (literal Home Assistant slots, 957 cases) the harness scored 450/957 (47.0%).

The set measures Home Assistant's own grammar with unseen device names; the generator already uses the same project's sentence templates as seed wording.

Blind label check, 200 rows of the v21 10,000-row sample, teacher qwen4-35b-a3b, seed 20261210, no request errors: act-versus-text agreement 179/200 (89.5%), same devices and values 131/200 (65.5%). By family under the same-devices-and-values measure: ordinary 80/114, junk 20/29, area 3/10, clarify 1/7, follow_up 7/7, status 7/7. Disagreement kinds: teacher acts where the gold label asks or declines 20, different tool 33, same tool on other devices 10, same devices with other values 5.

Most disagreements come from the teacher's own conventions (it looks up state instead of asking, and returns empty timer arguments), so the check is a list of rows to review, not a pass or fail gate.

Wording pile v3 (`training/configs/piles/wording_v3.jsonl`, sha256 cabfae63603febb8a909d667a428da9076df55967154b1b87626825d92ce2dd9): wording_v2's 1,934 templates plus 884 value templates written and verified by qwen4-35b-a3b. Writer: 1,399 candidates, 931 kept after filters (290 duplicates, 90 area-noun, 87 slot, 1 doubled noun); verifier: 884 agree, 28 disagree, 17 unnatural, 2 failed. Per op: lights.set_brightness 174, media_players.volume_set 168, lights.set_color 160, fans.set_speed 159, climate.set_temperature 118, covers.set_position 105. Build time: write 9 min 14 s, verify 50 s. A 1,000-row sample of the v18 compact recipe with this pile generated with every validation check passing; 175 of 1,000 rows were identical to the wording_v2 sample at the same position, so changing the pile reshuffles the corpus and is not a row-for-row comparison.

## SaySo trainer

### Wake mining: automatic positive Koda manifest (2026-12-30)

`sayso-training/scripts/wake_mine_koda_label.py` writes `koda_auto_positive.json` on the mining spool (`source: automatic`, label `positive`, capture ids only). Qualification requires `records/<id>/record.json` with `provider=koda_stream`, `fired=true`, a Koda ONNX basename in `model_path` (name contains `koda`, not a SaySo-only model), no manual `label`, no conflicting `phrase`, plus matching `outcomes/<id>.wake.json` (`kind=wake`, `accepted=true`, `suppressed=false`) and `outcomes/<id>.stt.json` (`kind=stt`, nonempty `stt_run_id` and `transcript`, no nonempty `failed_reason`, `underflow` not true). It does not edit `record.json` or include command text; `wake_mine_report.py --ingest` calls the same refresh via a scripts-dir import that also works under `from scripts import wake_mine_report`. The mining report ignores `koda_auto_positive` as a legacy clip stem. Verified with ephemeral spools exercising qualify/refresh paths, `python -m pytest scripts/test_wake_mine_report.py -q` from `sayso-training/` with `vendor/SaySo` initialized, and `git diff --check`.

### ROCm 10.2 and torch 2.14 for the trainer (2026-11-20)
llm VM, RX 7900 XTX. v19 350M final checkpoint, batch 4 x 1024 random tokens, bf16, gradient checkpointing, AdamW, median of 10 steps.

| stack | s/step | peak GiB | first-step loss |
|---|---|---|---|
| ROCm 7.2 (backup `/srv/llm/lfm/venvs/sayso-trainer.rocm72-bak-20261120`) | 0.252 | 5.24 | equal to 3 dp |
| TheRock ROCm 10.2, torch 2.14.0+rocm10.2.0 | 0.234 | 5.34 | equal to 3 dp |

- ROCm 10.2 is 7% faster for +0.10 GiB peak.
- causal_conv1d max error vs F.conv1d: 0.031 on both stacks.
- Logit parity between stacks: mean abs logit diff 0.06, argmax agreement 92.6% on random tokens.
- TheRock 10.2 reports `torch.version.hip` 7.17.26434.
- The llm VM trainer venv now runs the 10.2 stack (smoke passed). Rollback is the 7.2 backup above.

## Deployed

### Muse Glimmer 1.5 in prod: b13681 + patches 0025-0028 (2026-12-24)

Live since 2026-12-24 8:07 AM CT. Prod moved to Muse Glimmer 1.5 30B from Qwen4-35B-A3B Ora around 2026-12-22/23. Profile `/srv/llm/sayso/scripts/llm-host/profiles/muse-glimmer-1.5-30b.yml`, active through the symlink `/srv/llm/run/llama-compose.active`. Image `sayso/llama.cpp:b13681-glimmer4-vulkan` = upstream llama.cpp b13681 + patches 0025, 0026, 0027, 0028 (apply in that numeric order). Layout: 4 slots sharing a unified 262144-token context, f16 KV, all layers on GPU, about 20.1 GiB VRAM used, `--batch-size 512`, `--spec-type draft-dflash`, `--spec-draft-n-max 7`, `--ctx-checkpoints 8`, `--cache-ram 4096`, no mmproj. Environment: `LLAMA_SPEC_VERIFY_COLS=16`, `GGML_VK_Q4K_GROUP256=1`. Model files, sampling and template are the same as in the 2026-12-19/20 entry under Optional profiles.

Why the llama.cpp bump: b13024 parsed the Glimmer 1.5 template with a lazy grammar, so 13 of 60 replayed edit requests came back with broken tool calls; b13638 and later 0 of 60 (upstream #35283). Repo eval on b13024: 9/10 tasks.

`--batch-size 512` instead of 2048 (2 agents writing while 1 reads about 23k tokens): writers 2.8 -> 5.8-6.1 updates/s, longest pause 2.5 -> 0.7 s, reader 20.5 -> 22.3-22.9 s.

0025: VK_KHR_cooperative_matrix int8 kernel for Q4_K x 9 to 16 columns, adapted from the MIT-licensed kernel of github.com/kazuho/citri-museglimmer15-rx7900xtx. 16-token pass 55 -> 25 ms. `test-backend-ops` 197/197. KLD 0.00038 (existing mat-vec path 0.00034). 4 agents 139 -> 237 tok/s total. Works for any Q4_K; off switch `GGML_VK_DISABLE_FEW_COL_MM`. Replaces the rejected 0023 approach.

0026: `LLAMA_SPEC_VERIFY_COLS` caps the draft per slot to `max(1, cols / generating slots - 1)`, and DFlash-2 computes one shared block length per step (its graph asserts equal blocks). Same test window, aggregate tok/s for 1/2/3/4 agents:

| | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 0025 with n-max 3 | 107 | 158 | 215 | 251 |
| 0026 with n-max 7 | 126 | 211 | 230 | 241 |

The 4-agent step is 42.84 vs 43.35 ms (+1.2%).

0027: opt-in `GGML_VK_Q4K_GROUP256=1`. Folds once per 256 values instead of per 32 for more than 16 columns, with one activation scale per 256 values. 64-token pass 93.5 -> 55.4 ms, 512 tokens 537 -> 370 ms, 2048 tokens 2179 -> 1515 ms, 16 tokens unchanged at 25 ms. Accuracy over 12 x 1024 tokens against the 512-token pass without it: KLD 0.00146, perplexity 1.7875 -> 1.7883, same top token 99.05%; the existing 8-token path differs from the same reference by KLD 0.00049, same top 99.51%. First version with one activation scale per token: same speed, KLD 0.0105, perplexity 1.803, rejected. WARNING: only valid when every Q4_K block of the loaded models has one scale and one min per 256 weights; verified offline for the Glimmer target and drafter files; nothing checks it at runtime and other models would give wrong output silently, so never set it in another profile.

0028: when the checkpoint list is full the server drops the second-oldest checkpoint instead of the oldest, so the one after the fixed system prompt and tools survives. No extra memory. Same request with 0028 only: new session with the same system prompt 12.1 -> 1.4 s, shortened history 14.9 -> 4.2 s (9,516 tokens cached).

Live with all four: uncached 10k prompt 8.8 s (1215 tok/s prompt speed; about 12 s before), new session 1.3-1.5 s, shortened history 3.1-3.3 s, 2 writers next to a reader of about 23k tokens: reader 16.6-16.8 s, writers 7.8-9.3 updates/s, longest pause 0.6 s (the earlier 22.3-22.9 s figure predates 0026). Checks: tools 6/6, 24 replayed edit requests with 0 parser errors, stress 60/60, wrong key 401. Not run: the 10-task repo eval on this final image; multi-agent decode speed was not re-measured after 0027/0028.

Rollback: profile backups next to the profile: `.bak-20261224-pre-g256` (without 0027), `-pre-ckpt` (without 0027/0028), `-pre-load` (0025 only), `-b13638`, `-b13024`. Switching back to Qwen4-35B-A3B Ora: `gpu stop`, repoint the symlink to `qwen4-35b-a3b-ora.yml`, `gpu serve`.

### 4 slots x 64K with q4_0 KV (2026-12-10)

Live in prod since 2026-12-10 about 5:20 PM CT, at the user's request for 4 slots x 64K for concurrent subagents.

Agent workload A/B (agentsim: ~27K-token context, 4 turns of up to 800 tokens, ~1K tokens of tool text per turn; medians of alternating rounds):

- 4 x 64K with q8_0 KV spilled to GTT: peak VRAM 24551 MiB, GTT 2.7 GB; 4 agents 202 s.
- V-only q4_0 still spilled: GTT 2.7 GB, 4 agents 174-504 s.
- K and V (and draft K/V) q4_0 fit: peak VRAM 23424 MiB, GTT 1.1 GB; 1 agent 40 s, 4 agents 158 s, tools 6/6. Deployed.
- Previous prod (2 slots, 196608, q8_0) on the same workload: 1 agent 36 s, 4 agents 130 s, but agents 3 and 4 queue (first-token waits up to 71 s).

Cost: about 10% slower for one agent, and the quality effect of q4_0 KV was not measured.
Live check: total_slots 4, n_ctx 262144, tools 6/6. VRAM 23271 MiB at load.
Rollback: profile backup `qwen4-35b-a3b.yml.bak-20261210-pre-4slot`.

### Official Qwen4 MTP update (2026-12-08)
Live in prod since 2026-12-08 2:40 PM CT. Qwen published updated MTP weights; unsloth/Qwen4-35B-A3B-GGUF replaced only the blk.40 MTP tensors in shard 1 on 2026-12-07 (discussion 66; their B200 bench: draft acceptance 0.87/0.49/0.16 -> 0.85/0.68/0.54, mean accepted length 2.51 -> 3.07).
Shard 1 was patched in place with upstream MTP/graft_mtp.py (downloads only the 0.59 GB MTP range, sha256-checked, new sha256 9ac1d6d2), then re-trimmed with `bench/d2t_trim.py` (same K=32768 + 276 specials) into UD-IQ4_XS-d2t-mtp1207; shard 2 hardlinked.
Same image `sayso/llama.cpp:b13024-d2t-fuse-vulkan`, same flags, `--spec-draft-n-max 2`.
Gate: greedy temp-0 with drafting off is byte-identical old vs new 3/3 (main weights unchanged); with drafting on, outputs diverge at near-ties even for the old model versus drafting off, so a drafting-on identity check is not a valid gate on Vulkan.
A/B, idle host, 2 alternating rounds, mean of the two round medians, review/gen/edit tok/s: old MTP 168.2/164.9/191.9; new n-max 2 184.9/170.2/213.0 (+10%/+3%/+11%), accept 0.73-0.77 vs 0.62-0.66; new n-max 3 173.8/181.5/208.5; new n-max 4 184.8/166.8/221.1 -> keep n-max 2 (ties n-max 4 on review, steadiest runs, shorter drafts cost less with 2 slots busy).
Tools 6/6 on every config and on live prod. VRAM 22977 MiB unchanged.
Rollback: profile backup `qwen4-35b-a3b.yml.bak-20261208-pre-mtp1207`.

### HC_POST fusion on the Vulkan backend (2026-12-07)
Live in prod since 2026-12-07 12:20 AM CT. Image `sayso/llama.cpp:b13024-d2t-fuse-vulkan`, patch `patches/0022-vulkan-hc-post-sigmoid-scale-fusion.patch`: a Vulkan 3-op SIGMOID->SCALE->DSV4_HC_POST fusion, a port of upstream CUDA commit a8fd0643e.
Greedy temp-0 output identical 3/3; A/B +0.5-1% (review 165->166.5, gen 161->162 tok/s), total GPU time -2.3%, tools 6/6.
Rollback: profile backup `qwen4-35b-a3b.yml.bak-20261207-pre-fuse`.
Cumulative vs the 2026-12-04 starting profile (127/122/170 review/gen/edit): review +34%, gen +36%, edit +14%.

### Draft-vocab trim for the MTP draft (2026-12-06)
Live in prod since 2026-12-06 9:58 PM CT. Image `sayso/llama.cpp:b13024-d2t-vulkan`, patch `patches/0021-qwen4exp-mtp-d2t.patch` (d2t condition fixed for embedded MTP). Model dir `UD-IQ4_XS-d2t`: shard 1 rewritten by `bench/d2t_trim.py`, adding `blk.40.nextn.shared_head_head` and a d2t i32 tensor; the K=32768 top tokens are tallied by `bench/d2t_token_freq.py` from 14.3M Pi-session tokens, plus 276 specials = 33038 tokens, coverage 99.95%; shard 2 hardlinked.
This eliminates the draft lm_head q6_K m=248320 matvec (476 us per call).
Idle-host sweep 2026-12-07 (review/gen/edit): b13024 155/156/191 vs d2t 170/166/194. Accept 0.66 vs 0.68. Tools 6/6.
On d2t: n-max 3 = 162/157/217, n-max 4 = 133/127/204 (accept 0.50/0.40) -> keep n-max 2.
Rollback: profile backup `qwen4-35b-a3b.yml.bak-20261207-pre-d2t`.

### llama.cpp b13024, qwen4exp MTP hnorm fix (2026-12-06)
Live in prod since 2026-12-06 9 PM CT: prod moved to upstream llama.cpp b13024 (qwen4exp MTP hnorm fix). MTP accept 0.62 -> 0.68. Idle-host A/B: edit 166->191, review 150->154, gen 157->155 tok/s. Tried n-max 3: edit 213 but review/gen -10%, rejected.
Rollback: profile backup `qwen4-35b-a3b.yml.bak-20261207-pre-b13024`.

### Qwen4-35B-A3B on llama.cpp Vulkan (2026-12-04)
Prod default since 2026-12-04 5:46 PM CT. Image `sayso/llama.cpp:ggml-b12977-vulkan` (= ghcr.io/ggml-org/llama.cpp:server-vulkan, build b12977, commit 1579b0254). Model unsloth UD-IQ4_XS: 19.1 GiB GPU shard + 10.7 GiB n-gram/Engram table shard.
Host profile `/srv/llm/sayso/scripts/llm-host/profiles/qwen4-35b-a3b.yml`, activated by symlink `/srv/llm/run/llama-compose.active` then `gpu serve`. Rollback: `gpu stop; ln -sfn /srv/llm/sayso/scripts/llm-host/profiles/qwen3.8-27b-pi.yml /srv/llm/run/llama-compose.active; gpu serve`.
Key flags: `--override-tensor per_layer_token_embd=CPU`, `--lazy-mode on` (the n-gram table stays in host RAM, an explicit user-approved exception to the GPU-only rule), `--no-mmproj`, `-ngl 99`, `-fa on`, KV q8_0 (main and draft), `--ubatch-size 256`, `--ctx-size 196608 --parallel 2 --kv-unified`, `--ctx-checkpoints 8`, `--cache-ram 4096`, `--backend-sampling`.
Speculative decoding uses the MTP layer embedded in the unsloth GGUF (no `--model-draft`): `--spec-type draft-mtp,ngram-map-k --spec-ngram-map-k-size-n 16 --spec-draft-n-max 2 --spec-draft-sampling probabilistic`.
Sampling temp 1.0, top-p 0.95, top-k 20, min-p 0, no penalties. `--reasoning-effort high`. Chat template `chat_template.pi.jinja` maps Pi efforts (medium->high, minimal->low, none/off or enable_thinking=false -> thinking off; the stock template only accepts xhigh/high/low/off). VRAM 22922 MiB at load.

Speed, SOLO ~24k depth, thinking on, tok/s (edit/review/gen):
- Starting profile 170/127/122; tuned profile 202/165/157 (+19/+30/+28%).
- PAIR ~205 combined; prefill ~1620 tok/s at 24k.
- Versus Qwen3.8-27B-pi (thinking, medium): SOLO edit 154 vs 89, review 144 vs 81.
- Depth (1 stream, decode/prefill tok/s): 30k 122/1779, 106k 100/1268, 162k 90/741, 196k 77/338.

Quality: Qwen4 at reasoning high scored repo eval 10/10, same as Qwen3.8-pi, but used 1.8x output tokens and +65% wall time (3468 vs 2104 s). Tools 6/6.
Decode is power-capped: 292-294 W at the 294 W cap; raising the cap needs root and was not done.

### Faster speculative rounds on Nib (2026-12-02)
Image `sayso/nib:v0.4.1-kopt`, patch `patches/0016`. Changes:
- Fused verify KV prep: KV store, short conv, q prep and r reltable prep in one kernel.
- The batched mix+QKV launcher runs in coresident row groups instead of falling back to per-row launches.
- Padded LDS stride in the m-row lm_head GEMV used by verify and the drafter.

Output is bit-identical (selftest: verify rows identical to sequential decode, rollback exact; same generated token ids).
Why: an in-process stage timer (`NIB_STAGE_PROF=1`, needs `--no-graph`, off in prod) showed verify at m=2 cost 13.1 ms vs 9.5 ms for a decode step, with QKV, FFN routing and per-row extras far above decode, and the draft at 3.0 ms.

- nib gen on a 125,698-token prompt: 150.6 -> 167.5 tok/s; draft 3.04 -> 2.35 ms, verify 16.28 -> 15.0 ms per round, tok/round 3.00 unchanged.
- Production A/B at ~126k (two alternating rounds vs v0.4.1-mpark): gen 193.3/193.1 -> 215.1/215.0, review 114.8/114.8 -> 126.2/126.1, edit 159.8/159.9 -> 177.1/177.0 tok/s (+10-11%).
- 3-conversation replay 30/30 replies identical; server, park, tool and vision tests pass.

Rollback: profile backup `inkling-2-mini.yml.bak-20261202-pre-kopt`.

### Multi-park conversation cache on Nib (2026-12-01)
Image `sayso/nib:v0.4.1-mpark`, `NIB_PARK_MAX=2`. Up to two evicted conversations share a 99,968-token VRAM pool (LRU; conversations under 4,096 tokens are not parked).
A restore lands the parked rows in slot-0 spare rows, so the pool never has to hold both. The first version restored only every other request in a 3-conversation rotation for that reason.

Replay of the 2026-12-01 production request trace (219 requests over 32 conversations, same order and prompt sizes, mean prompt 36.6k tokens, temp 0, max_tokens 256):
- Total 2,092.9 s -> 972.5 s (2.15x, 54% less time).
- Prompt reading 1,858.5 -> 731.2 s. Full re-reads (>4k new tokens) 205 -> 98.
- Against each conversation served alone on the old build (the never-evicted reference): identical replies 166/219 vs 109/219 for the old build; conversations fully identical 22/32 vs 19/32. Cold re-reads shift numerics slightly; restores are bit-exact.

3-conversation replay (44k/47k/28k growing, 30 requests): 423.1 s -> 182.7 s; 29/30 replies identical to each-alone vs 21/30.
Solo ~126k gen/review/edit 193.0/114.6/159.7 tok/s (unchanged), tools and vision ok, free VRAM 2.8 -> 0.7 GiB.
Rollback: profile backup `inkling-2-mini.yml.bak-20261201-pre-mpark`.

### Parked conversation cache on Nib (2026-12-01)
Why: the 2026-12-01 prod log showed 64% of server time was prompt reading, and 95% of that was full re-reads from two Pi conversations alternating on the single slot.
On slot-0 eviction the conversation's state (global KV rows, SWA rings, short-conv histories, Quest page metadata, DFlash 2 ring, restore point) moves to a VRAM park area and is swapped back on return.

Two conversations 49k -> 63k and 21k -> 35k alternating, 20 requests: 249.4 s -> 60.3 s; replies 20/20 identical to each conversation alone. Solo speeds unchanged.
Superseded the same day by multi-park.

### Inkling-2-Mini on Nib (2026-12-01)
Initial stack on Nib v0.4.1 + patch 0012 (API auth, retry reuse; park patches 0014/0015 were added the same day, see above): pi-adapted weights, DFlash 2 drafter, 1 slot x 163840, q8_0 KV, sparse 224, ubatch 1024, `NIB_NGRAM=0`.
Solo ~126k-token gen 193 / review 115 / edit 160 tok/s; prefill ~3,570 tok/s.
Identical retry 0.09 s instead of a 35 s re-read.

### One slot, 163840 context (2026-11-12)
The user chose a single-stream focus. VRAM 23999 MiB vs 24285 with 2 slots, since one recurrent state is gone.
GTT 388 MiB at load. A second request now queues. Alternating conversations evict each other from the slot;
the server restores them from its RAM prompt cache (~1.1 s TTFT in the bench).

### ngram-mod back for one slot (2026-11-12)
With one slot, map-k's index stays stale when the slot switches conversation, so the new prompt gets zero ngram drafts
(299/299 accepted = MTP only). Live 1-slot edit runs: map-k 133.2 / 121.9 / 94.3 / 93.6 (median 108.1) vs
ngram-mod 122.5 / 161.5 / 174.6 / 179.8 (median 168.1). Review 63.9 vs 59.9 (-6%).
The fix would be a host-side map-k reset on prompt change, which is out of scope.

### No mmproj (2026-11-11)
`-hf` auto-loaded the 0.93 GB F16 mmproj. VRAM was 24493 of 24560 MiB, and 1716 MiB sat in GTT.
With `--no-mmproj`: GTT 381 MiB (583 after bench), VRAM 24285 MiB. Live SOLO edit 154.0 -> 160.1, review 60.9 -> 63.0.
Images are used only with the atomic profile.

### ngram-map-k size_n 16 (2026-11-11)
Replaces ngram-mod. Edit SOLO 135.9 -> 152.6 (+12%), review 59.7 -> 64.6 (+8%). Pi sampling. Superseded 2026-11-12 by ngram-mod (one slot).

### Non-unified KV, 2 slots (2026-10-20)
Same-day PAIR at 30k x 2, 3 samples each. Unified 96.2 / 84.0 / 87.6 vs non-unified 103.4 / 103.4 / 97.5 combined t/s.
GTT 309 -> 189 MiB. Per-slot context raised from 61440 to 81920 on 2026-10-21.
A single stream reads only its own KV, and Pi folds context near 40k, so unified's larger shared pool goes unused. Superseded 2026-11-12 by one slot.

### Swift-1.5 model (2026-10)
`ukisai/Swift-1.5-Qwen3.8-27B-GGUF:Q4_K_M`, a reasoning-efficient fine-tune of Qwen3.8-27B.
Anti-loop sampling since 2026-10-05: T1.0, top_p 0.95, top_k 20, repeat 1.05, freq 0.3, reasoning effort medium.

### GQA token packing in the scalar FA kernel (2026-09-30)
The Vulkan scalar FA kernel gave every query token its own workgroup, so verify batches re-scanned the KV once per token.
Cost was ~26 µs per workgroup pass over 30k KV regardless of rows per tile, so fewer passes is what matters.
The patch packs T tokens x 6 GQA heads into one tile (T=4 when there are exactly 4 tokens, else 2; 32-row tile).
T rides in bits 16-23 of `mask_n_head_log2` because the FA push constants are at the 128-byte limit.

Kernel (per layer, 30k KV, hd256, GQA 6, q8_0):

| Query rows | Before | After |
|---|---|---|
| 1 | 132 µs | 132 µs |
| 2 | 243 µs | 172 µs |
| 4 | 428 µs | 289 µs |
| 8 | 807 µs | 572 µs |

End to end (two alternating A/B rounds, acceptance unchanged):

| | `d280808-fa2` | `d280808-fa2pack` |
|---|---|---|
| SOLO | 59.6 | 61.6 |
| PAIR | 76.5 | 88.7 |

Traffic is ~70% single-stream, so the weighted gain is smaller than the PAIR figure.

### Earlier
- Idle-slot eviction fix: `--no-cache-idle-slots` (unified KV was clearing idle slots on every new request, forcing 30k re-prefills).
- Model: unsloth UD-Q4_K_M; MTP head rebuilt with Q8_0 layer and Q4_0 output; server sampling defaults T0.7/p0.8/k20.
- FA2: scalar path forced for small GQA row counts, split-k tuned (12-22% on RDNA3).

## Optional profiles

### Muse Glimmer 1.5 30B + DFlash-2 (2026-12-19/20, optional, not active)
Superseded 2026-12-24 by the deployed b13681 entry at the top of '## Deployed'.

Measured on the GPU host, image `sayso/llama.cpp:b13024-d2t-fuse-vulkan`. Profile `/srv/llm/sayso/scripts/llm-host/profiles/muse-glimmer-1.5-30b.yml`; prod remains `qwen4-35b-a3b-ora.yml`. Model files `/srv/llm/nvme/models/muse-glimmer-1.5`: Meta `meta-models/Muse-Glimmer-1.5-30B-GGUF` `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (14.6 GiB) plus `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` DFlash-2 drafter (1.75 GiB); no mmproj (`--no-mmproj`). Layout `--ctx-size 262144 --parallel 4 --kv-unified`, f16 KV, 21.0 GiB VRAM, tools 6/6. Spec flags `--model-draft <drafter> --spec-type draft-dflash --spec-draft-n-max 3`. Sampling temp 1.0, top_p 0.95, top_k 64, `--reasoning-effort high`. `chat_template.pi.jinja` is Meta's template with Pi efforts minimal/none/off mapped to low (the stock template raises on anything but low/medium/high/xhigh).

SOLO decode tok/s at ~22k depth (review/gen/edit), swept by `--spec-draft-n-max`:

| `--spec-draft-n-max` | review/gen/edit |
|---|---|
| 3 | 87/82/97 |
| 4 | 92/81/117 |
| 5 | 90/83/115 |
| 6 | 88/82/128 |
| 7 | 75/74/118 |
| 8 | 36/31/50 |
| 10 | 35/29/48 |
| 15 (Meta's recommended value) | 34/32/54 |
| no draft | 46/46/46 |

Qwen4-35B-A3B Ora on the same bench: 181/175/171. Prefill: Glimmer ~830 vs Ora ~1470 tok/s.

Cause: llama bench forward cost at 22k depth for 1/2/4/8/16 tokens is 25.8/28.0/34.9/41.2/93.1 ms. The Vulkan mat-vec path covers at most 8 columns; a 16-token verify switches to MUL_MAT (97% of GPU time). draft-dflash2 gives identical results to draft-dflash.

Concurrency, aggregate tok/s for 1/2/4 streams at ~22k each (review | edit):

| config | review 1/2/4 streams | edit 1/2/4 streams |
|---|---|---|
| n-max 6 | 80/61/105 | 115/80/138 |
| n-max 3 | 83/122/104 | 98/145/121 |
| no draft | 46/87/146 | 46/87/146 |
| Qwen4 Ora | 162/215/177 | 137/249/190 |

Batched verify sums all active slots' drafts, so n-max 6 with 2 streams (14 columns) hits the cliff; n-max 3 keeps 2 streams at 8 columns, so it was chosen (the cost is single-stream edit 128 -> 97).

Rejected/notes: Meta's n-max 15 is CUDA guidance; b13024 has no load-adaptive draft length. Next lever: Vulkan mat-vec for 9-16 columns (halo-box/strix-llama.cpp PR #310; ggml-org/llama.cpp issue #25356) - measured and rejected, see the 2026-12-20 entry under 'Rejected (measured)'.

## Rejected (measured)

### Vulkan mat-vec for 9-16 columns (2026-12-20)

`patches/0023-vulkan-mmv-9-16-cols.patch` ports halo-box/strix-llama.cpp PR #310 onto llama.cpp b13024 + patches 0021 + 0022 and admits device 0x744C next to 0x1586; region rules unchanged (tuned on gfx1151). Test image `sayso/llama.cpp:b13024-d2t-fuse-mmv16-vulkan`, not deployed.

llama bench forward cost at 22k depth, Glimmer, ms:

| tokens | 8 | 9 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|
| stock | 41.1 | 92.9 | 92.0 | 92.8 | 92.7 | 92.7 |
| patched | 42.6 | 46.9 | 49.4 | 55.2 | 64.8 | 85.8 |

16 stays slow: Q4_K FFN gate/up m=19968 is outside the 15-16 column region.

Correctness: KLD vs stock 12-token (int8 matmul) logits, Glimmer, 4 x 512 tokens: patched 12/14-token passes mean 0.000408, max 0.037, same top 99.41%; stock's own mat-vec path (4/8-token passes) mean 0.000348, max 0.033, same top 99.31%; stock 14-token pass 0.000000. The difference is the existing mat-vec vs int8-matmul kernel gap, not an error.

Glimmer SOLO review/gen/edit tok/s at ~22k with the patch: n-max 6 = 88/82/128 (same as stock), 8 = 70/67/110 (stock 36/31/50), 10 = 68/55/103 (stock 35/29/48), 13 = 48/46/73, 15 = 37/36/63 (stock 34/32/54). Acceptance falls with draft length, so n-max 6 stays the single-stream best.

Glimmer concurrency, aggregate tok/s 1/2/4 streams (review | edit): stock n-max 3 = 83/121/106 | 98/148/121; patched n-max 3 = 82/121/113 | 98/145/133; patched n-max 6 = 80/85/108 | 115/117/135 (stock n-max 6 was 80/61/105 | 115/80/138).

Qwen4 Ora prod profile, stock vs patched image, aggregate 1/2/4 streams, two alternating rounds: review stock 162-167/190-215/164-167, patched 165/211-218/163-169 (flat); edit stock 139-152/238-251/178-199, patched 101-105/211-212/175-178 (single-stream edit about -30%).

Verdict: rejected for prod (edit regression; prod's n-gram drafts give wide verify batches and the gfx1151 regions lose on some Qwen4 shapes); for Glimmer it only adds 6-10% at 4 streams, so the Glimmer profile stays on the stock image with n-max 3. A retune of the region table on gfx1100 would be needed before reconsidering.
Superseded 2026-12-24 by patch 0025 on b13681 (see the deployed entry at the top of '## Deployed').

### Citri 0.3.3 (2026-12-24)

Rejected. One resident sequence, so parallel subagents queue; 4 agents 21-24 tok/s aggregate with default settings against 112-140 for llama.cpp at that time.

### Upstream llama.cpp PRs 35740/31156/35644/35300 on b13681 (2026-12-24)

Rejected. About 4-5% per step at 1-2 agents, 0 at 4.

### Strata 0.2.29 Qwen4 Compact, 4 x 64K (2026-12-10)

- Strata terminal 0.2.29, engine strata-q4-lite 0.1.76 hip-rx7900, Compact pack (2.13 bits per expert weight; the pack card gives 89.3% top-1 agreement) with MTP, `--parallel 4 --kv int8`, STRATA_BATCH_QSA_STREAM_OPT=1 (STRATA_FORK_ROUTER_ROWS from issue 8656 is a fork patch, not upstream).
- Only Compact keeps all experts in VRAM at 4 x 64K on 24 GB (Balanced about 25.7 GiB); Qwen4 --parallel is offered only for the .strata packs, never the Unsloth GGUF builds.
- Short-prompt bench vs llama.cpp 2 slots: 1/2/4 sessions total 131/141/208 vs 140/191/192 tok/s.
- Agent workload (same as the 4-slot entry above): 1 agent 77 s, 4 agents 278 s, because the engine re-reads the whole conversation every turn (later-turn first token about 14 s; the standalone Qwen4 engine ignores --conversation-cache-mib).
- All 10240 experts in VRAM, peak 17.3 GB, no spill. Not deployed; files kept under /srv/llm/nvme/strata.

### pi-adapted LoRA at runtime (2026-12-09, reverted)
- Live in prod 2026-12-09 from about 11:45 AM CT, reverted the same day after the repo eval.
- Adapter harness-hub/Qwen4-35B-A3B-pi-adapted: a PEFT LoRA (rank 32, alpha 64) on attention q/k/v/o of the 10 full-attention layers (3, 7, ..., 39); the MTP layer is not adapted. Its card reports 2-13% fewer output tokens per solved task under pi at every effort, with pass^3 within noise.
- Converted with llama.cpp convert_lora_to_gguf.py (--base pointing at a directory holding Qwen/Qwen4-35B-A3B config.json and tokenizer files, because the available transformers does not know qwen4_moe) to a 13.8 MB F16 GGUF, and loaded with `--lora` on top of UD-IQ4_XS-d2t-mtp1207; `/lora-adapters` reports scale 1.0.
- Not merged into the weights: llama-export-lora writes merged tensors as F16, about +250 MB VRAM because these attention weights are Q8_0, while the runtime cost is under 1%.
- A/B, 2 alternating rounds, mean of round medians, review/gen/edit tok/s: with LoRA 168.7/168.1/232.0 vs without 185.5/169.1/212.8; draft acceptance 0.77 both. Gen is the per-token cost (-0.6%); review and edit move because the adapter writes different text. Greedy output differs from the base on 1 of 3 prompts, all coherent. Tools 6/6 in both rounds and on live prod. VRAM 23038 MiB (+61).
- Repo eval: 10 ajax-model-router commit tasks under pi on live prod, tasks interleaved adapter vs base (base = per-request LoRA scale 0), effort high: both 10/10. Output tokens adapter 111.7k vs base 123.1k (-9%), wall 2081 vs 1779 s (+17%), tool calls 362 vs 378. One task (312219a: base 25.3k vs adapter 5.9k tokens) drives the token gap; on the other 9 the adapter used about 8% more tokens, and base used fewer tokens on 6 of 10 tasks. Two outage-killed tasks were rerun outside the interleave. Same pattern as the 2026-11-18 Qwen3.8 pi-adapted eval. Verdict: reverted to base.
- Profile restored from qwen4-35b-a3b.yml.bak-20261209-pre-pi-adapted; the LoRA profile is kept as qwen4-35b-a3b.yml.bak-20261209-pi-adapted-live and the GGUF stays at /nvme/models/qwen4-35b-a3b/pi-adapted/.

### Host-side knobs and host-gap profile (2026-12-08)
- Same A/B, old MTP base: `--no-spec-draft-backend-sampling` 163.4/160.0/187.2 (-3%); `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` 165.9/160.8/186.5 (-1..-3%).
- Host-gap profile (perf from a CAP_PERFMON sidecar container, symbols from the image libraries): per ~15 ms decode step the main thread spends ~10 ms on CPU, mostly overlapped with the GPU; serial host time is ~2-2.5 ms: MTP graph rebuilds ~0.7 ms (catch-up and draft alternate on the draft context, and graph reuse only matches the previous graph, so MTP graphs are never reused), draft sampling plus syncs ~0.8 ms, target graph rebuilds ~0.25 ms (target reuse is ~97% single-stream), input setup ~0.35 ms.
- Re-recording Vulkan commands for the 2530-node verify graph is the largest CPU cost (~30%) but overlaps GPU work.

### Qwen4-35B-A3B experiments, no gain (2026-12-07)
- `--spec-draft-p-min 0.5` with probabilistic draft-mtp, n-max 3: edit 181 / review 121 / gen 112 vs 184/168/161 (accept 0.69, but drafts drop to 0 when the sampled top-1 is below p). Do not combine p-min with probabilistic draft sampling.
- n-gram key-size sweep (one round, host loaded; edit/review/gen): size-n 16 170/155/149 vs 4: 140/113/142, 6: 133/125/145, 8: 150/141/146, 12: 154/152/146, +ngram-mod 170/150/140 -> keep 16. In the edit bench, drafts are almost all MTP; n-gram rarely fires.
- Merged expert gate/up (`bench/gguf_merge_gate_up.py` -> UD-IQ4_XS-d2t-gu, 41 layers; the loader reads `ffn_gate_up_exps` natively): greedy 3/3 identical, tools 6/6, but A/B flat (review 152.2-152.9 vs 151.2-153.0, gen 147.8-149.8 vs 148.1-150.2, edit 172-176 vs 171-176); MUL_MAT_ID 107.3->101.6 ms, total GPU -0.5%. Not adopted.

### Qwen4-35B-A3B tuning, no gain (2026-12-04)
- Default ubatch 512 at 196608 spills ~620 MiB to GTT; ubatch 1024 spills 3 GiB and halves decode.
- `--spec-draft-n-max` 1/3/4: no better than 2. Greedy draft with `--spec-draft-p-min`: no gain. ngram-mod: no gain. MTP-only: no gain. Draft KV q4_0: no gain.
- `GGML_VK_FORCE_MMVQ` / `GGML_VK_DISABLE_MMVQ` / `GGML_VK_MAX_NODES_PER_SUBMIT` / `GGML_VK_KEEPALIVE` / `GGML_VK_ENABLE_MEMORY_PRIORITY`: no gain.
- ROCm image OOMs at 196608 (no GTT fallback). Q4_K_XL does not fit with MTP + context.
- bartowski Q4_0 was +3-7% on review/gen, but quality is unchecked; not used.
- A Vulkan matvec workgroup-size patch for small q8_0 shapes (RDNA3, m<=1024 k>=2048 -> large workgroup) passed test-backend-ops 170/170 but was flat end to end (review 151 vs 151); discarded. Small n=3 matvecs (4-8 us) look dispatch-bound.

### Round-speed ideas that did not help on Nib (2026-12-02)
- Per-row verify fallbacks: INKLING_VROW_QKV 129.8, INKLING_VROW_MOE 132.8 vs 150.9 tok/s.
- Software prefetch in the verify QKV GEMV, drafter attention tile 16->32, lm_head prefetch depth 3->6, row-group fallback for the FFN router launchers: all within noise of 166.6.
- Drafter GEMV block size by row count plus interleaved attention scores: slower (165.0, draft 2.35 -> 2.62 ms).
- Verify MoE is close to its weight-read cost; further decode gains need higher drafter acceptance (tok/round 3.0 at avg_m 3.65).

### Prompt-lookup n-gram drafts on Nib (2026-12-01)
Host-side n-gram candidates mixed into DFlash 2 solo rounds. The first round never fired; the second regressed gen.
Kept in the code (patch 0013) but off: `NIB_NGRAM=0`.

### Context sweep, 2 slots (2026-11-12)
KV costs 36 KiB per token: 16 attention layers, 4 KV heads x 256 at q8_0, plus the MTP layer.

| arm | weights | V cache | per-slot ctx | edit SOLO | review SOLO | GTT loaded/after bench MiB |
|---|---|---|---|---|---|---|
| A | Q4_K_M | q8_0 | 81920 | 154.3 / 153.6 | 60.9 / 60.8 | 385 / 587 |
| B | Q4_K_S | q8_0 | 94208 | 155.4 | 68.1 | 257 / 459 |
| C | Q4_K_M | q4_0 | 102400 | 151.9 | 61.4 | 273 / 475 |
| D | Q4_K_S | q4_0 | 118784 | 153.2 | 65.9 | 305 / 414 |

- All arms passed toolcheck 6/6.
- PPL @32k on Q4_K_M: V q8_0 1.6727 vs V q4_0 1.6741.
- D was live briefly (live edit 161.5, review 69.5, GTT 301/410).
- It was replaced by user choice: Q4_K_M quality (card KLD 0.0154 for Q4_K_S vs 0.0134 for Q4_K_M) and one slot.
- Q2_K draft-head output: acceptance 0.669 vs 0.692, tok/s within noise.
- Mesa 26.2.3, `--spec-draft-p-min 0.5`, MTP n4/n5, q4_0 KV, UD-IQ4_XS, unsloth MTP head.
- `GGML_VK_FA_SPLITK_MULT` sweep: the default is already best.
- Turning GQA packing off for small batches: 8 rows 689 µs vs 808 µs, but worse at 4 rows.
- f16 KV: same FA time as q8_0 at 4-8 rows, so FA is not bandwidth- or dequant-bound.

### Stock unsloth V3.1 quants vs Swift (2026-11-11)

| arm | edit SOLO r1/r2 | review SOLO r1/r2 | GTT loaded/after bench MiB | VRAM MiB | SaySo-code PPL |
|---|---|---|---|---|---|
| Swift-1.5 Q4_K_M | 153.3 / 151.7 | 60.7 / 60.9 | 385 / 587 | 24285 | 2.196 |
| V3.1 UD-Q4_K_M | 169.2 / 169.0 | 61.0 / 60.9 | 233 / 342 | 23600 | 2.112 |
| V3.1 UD-Q4_K_XL | 164.7 / 164.4 | 55.4 / 55.6 | 385 / 738 | 24492 | 2.117 |

- Every arm passed toolcheck 6/6. Idle GTT was ~20 MiB. The run alternated S Q X X Q S without mmproj (S = Swift, Q = V3.1 UD-Q4_K_M, X = XL).
- XL is out: review -9% and VRAM full.
- Stock Q4_K_M is +11% on edit and ties on review, but it was rejected. Over 21 days of Pi sessions (4554 Swift replies), thinking was 64% of Swift's output by characters. Thinking runs at review speed, where the models tie. Swift's card claims 16-58% fewer thinking tokens; stock wins only if that reduction is under ~3%.
- PPL is not comparable across the fine-tune and the base model.

## Notes
- Pi traffic before the change (21 days, 81920 cap): p50 30k, p90 59k, p99 74k, max 78k. Pi's context-fold now folds only at the budget, 147456 (0.9 x 163840), with the threshold ladder off.
- GPU power cap (2026-10-05): the `llm` VM's RX 7900 XTX allows 294–327 W;
  the cap was set by hand to the 294 W minimum. No tok/s impact has been measured.
  `host/gpu-power-cap.service` provides boot persistence; the unit has not been
  installed on any host as part of this change. See the README for installation
  and revert commands.
- The FA sparse-gather path exists but is dead here: the graph always passes `n_kv_max = 0` and the host restricts sparse to f16 KV.
- The full `FLASH_ATTN_EXT` suite in `test-backend-ops` already fails ~1800 cases on this build without the patch (sinks, odd head sizes). The Qwen shapes in `patches/0002` pass, including with packing.
- Remaining per-cycle cost (solo, ~36 ms): weights ~25 ms, dispatch ~7 ms, draft steps ~4 ms. The draft lm_head (q4_0, 248k x 5120) is bandwidth-bound at ~880 GB/s.
- Open ideas: fine-tune the MTP head on real traffic (higher acceptance, est. +15-20%, needs training and a parity harness), and dispatch/launch overhead.
- `hfbench.py` disables thinking, but about two-thirds of real output is thinking, so review SOLO is the closest proxy for real traffic.
- Open ideas for Qwen4-35B-A3B (not done): raising the power cap (needs root), SCALE->SILU fusion in hc_mix (~1%), and fine-tuning the MTP head on real traffic. The draft-head vocabulary shortlist is done: the draft-vocab trim entry (2026-12-06).
- Host gap (2026-12-08 profile): the largest serial item is MTP graph rebuilds (~0.7 ms/step, ~4-5%); a fix needs per-shape scheduler state on the draft context, not just a graph cache.
- Qwen4 prod tok/s drops about 9% when heavy CPU/RAM jobs run on the llm VM, because the n-gram table lives in host RAM.
- Decode anatomy (2026-12-07): the verify graph is ~11.9 ms with 2530 nodes (~62 per layer); matvecs ~6 ms; tiny ops (~2 us each) ~5-6 ms. The GPU is ~80% busy in decode at ~260 W (cap 294 W), so ~20% is host-side step gap, out of scope per AGENTS.md.
