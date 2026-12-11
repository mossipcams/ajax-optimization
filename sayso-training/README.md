# SaySo training and wake tooling

This directory contains the training tools imported from SaySo. Run the commands
in the older training and wake runbooks from this directory: `training/.venv`,
`training/configs`, `satellite/models`, and `scripts/` are relative to here.

The canonical end-to-end LFM training pipeline — stages, commands, artifacts, and the invariants a run must not deviate from — is documented in [docs/PIPELINE.md](docs/PIPELINE.md).

| Path | Purpose |
|---|---|
| `training/` | Corpus generators, adapters, recipes, fixtures, tests, and training/export commands. |
| `scripts/` | Wake corpus, mining, training, and host utilities. |
| `satellite/models/` | Local wake recipes and generated model/data directories. |
| `satellite/eval` | Relative link to the upstream wake evaluation tools and fixtures. |
| `docs/` | Imported plans and runbooks; host paths describe the original deployment. |
| `vendor/SaySo/` | Git submodule supplying evals, `sayso_contract`, Home Assistant fetch/websocket helpers, and `satellite/sayso` runtime code. |
| `schemas`, `custom_components`, `evals` | Relative links to upstream resources used by existing recipes and compatibility checks. |

## Initialize and run

From the ajax-optimization root:

```bash
git submodule update --init sayso-training/vendor/SaySo
cd sayso-training
python3.12 -m venv training/.venv
source training/.venv/bin/activate
python -m pip install -r training/requirements.txt numpy scipy soundfile
source ./env.sh
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
python -m pytest training/tests scripts -q
python -m generators.cli --help
python scripts/wake_train.py --help
```

The submodule is pinned to SaySo `origin/main` commit
`f854c8c5b4bd7c763d27c91dc33c5a5c865984cb`. Normal initialization uses the recorded
commit; it does not follow later upstream changes.

The full test suite is the verification gate, and it runs locally. Use
`scripts/ci-local.sh` from anywhere in the checkout. It exports the merge of `HEAD`
with `origin/main` into a temp tree, fills `vendor/SaySo` from the pinned submodule
commit, and runs `python -m pytest training/tests -q` in a Python 3.12 venv with the
exact CI pins (`SAYSO_CI_VENV`, default `~/.cache/sayso-ci/venv`):

```bash
sayso-training/scripts/ci-local.sh
sayso-training/scripts/ci-local.sh --remote USER@HOST
sayso-training/scripts/ci-local.sh --post
```

`--remote` streams the same tree and script to a temp dir on the host and runs the
suite there (use the llm VM for heavy runs). The last line is `local-ci: PASS|FAIL
<counts> head=<sha> main=<sha>`, and the exit status is pytest's. The result is
recorded under the git dir for `HEAD`. `--post` sets a `local-ci` commit status on
`HEAD` from that record; it fails if `HEAD` has no record or is not pushed.

The GitHub pull request job (`.github/workflows/sayso-training.yml`) is light. It runs
`training/tests -m 'not slow'` with only the non-tokenizer pins, which skips the
Hugging Face tokenizer tests. There is no nightly job and no manual dispatch. The fast
set includes the runtime-contract behaviour tests, which check the generator output
against the live Home Assistant result shapes (query tools, timers, labels). They need
no network access to Home Assistant and no secrets. To run only the fast set locally:

```bash
python -m pytest training/tests -m 'not slow' -q
```

`training_paths.py` defines the shared Python search path. `env.sh` exports it
for direct scripts and their subprocesses; pytest and `./sayso` load the same
setup automatically. Local training and wake scripts take precedence over the
copies in the upstream checkout. The generator bootstrap also loads it when a
caller starts Python with a cleared environment. The two files in `training/scripts` named
`fetch_ha_home.py` and `ha_websocket.py` link to their submodule implementations,
so existing `scripts.fetch_ha_home` and `scripts.ha_websocket` imports keep working
without copied modules. `scripts/preflight.py` runs the upstream validator with
the local training packages and configuration.

Use `./sayso run --model <profile> --hypothesis "<text>"` to chain the promotion
pipeline unattended (`generate`, `validate`, `canary`, `promote-dataset`, `train`,
`select`, `eval`, then queue the model if it passes), and `./sayso status --json` to read
its state. The stage commands also run by hand: `generate`, `validate`, `canary`,
`promote-dataset`, `train`, `select`, `eval`, and `promote-model`. `select` is CPU
auto-eval of the final and mid-run checkpoints, with no dev suite. `promote-model` is
the manual step after a model is queued; deployment stays separate. Training and wake
jobs still require the GPU host and its lock. The stages, `run.json`, the ledger, and the
promotion queue are described in [docs/PIPELINE.md](docs/PIPELINE.md). Install
`satellite/models/requirements-wake-train.txt` in the host training environment
for actual wake training; it is not needed for the basic CPU tests. The existing
`test_lfm_python_parse.py` imports the Home Assistant integration directly and
needs its runtime dependencies (see `vendor/SaySo/pyproject.toml`) in a compatible
Python environment. Without those dependencies, pytest stops during collection.
Some generator tests also need the Hugging Face tokenizer cache or network access;
optional wake trainer/model checks may skip when those dependencies are absent.

The promotion CLI defaults to the container mount
`/workspace/host/ajax-optimization/sayso-training`; set
`SAYSO_TRAINING_HOST_ROOT` if the host mounts this checkout elsewhere. The GPU
wrapper's compose default is
`/srv/llm/ajax-optimization/sayso-training/scripts/llm-host/llama-compose.yml`,
overridable with `GPU_LLAMA_COMPOSE`. Dataset, model, cache, and run paths under
`/srv/llm` remain host storage locations. No host deployment is performed by
initializing this tree.

`scripts/llm-host/llama-compose.yml` overlaps the parent repository's
`compose/llama-compose.yml`. They have not been merged; review the overlap before
deploying either. The parent's 4-slot/128k KV constraints apply to serving.

`scripts/publish_model.sh` targets releases in `mossipcams/SaySo` and updates
constants in the submodule checkout. Publishing therefore leaves that checkout
dirty for a separate upstream review; it does not update the recorded gitlink. Its
`DEFAULT_MODEL_SHA256` rewrite accepts both the single-line and parenthesized forms.

## home-llm eval harness

`scripts/homellm_eval.py` runs the SaySo promotion suite through
[acon96/home-llm](https://github.com/acon96/home-llm)'s prompt construction and tool-call
format (pinned to commit `83531a95fc4beecec9c38c996a9b033426691802`, `home-functiongemma`
preset) against any OpenAI-compatible `--base-url`, then scores the results with the
existing SaySo scorer. Serve a model with llama-server and point the harness at it:

```bash
# acon96/Home-FunctionGemma-270m GGUF: the GGUF embeds the FunctionGemma chat template
llama-server -m Home-FunctionGemma-270m.q4_0.gguf --jinja --port 8080

# SaySo champion (SaySo LFM v20 350M Q4_K_M,
# /srv/llm/lfm/runs/sayso-promotion/SaySo-LFM-v20-350M-Q4_K_M.gguf): trained on the
# compact (home-llm text) prompt, release model-v5
llama-server -m SaySo-LFM-v20-350M-Q4_K_M.gguf --jinja --port 8080

python scripts/homellm_eval.py --base-url http://127.0.0.1:8080/v1 --model <model-id> \
  --label home-functiongemma-270m --out /tmp/homellm-eval.json
python scripts/homellm_eval.py --dry-run --limit 3
```

`--dry-run` renders the home-llm-format system prompt, user turn, and OAI tool list for
the first N cases without calling a server. The output JSON records the home-llm SHA,
model label, per-case raw model text and parsed tool calls, scorer outcomes, and every
deviation from home-llm behavior. To build a fresh GGUF from the champion checkpoint
(`/srv/llm/lfm/runs/sayso-promotion/v350m-v18-merged-full/final`), run llama.cpp's
`convert_hf_to_gguf.py` in the trainer container, then
`python training/scripts/export_gguf.py <f16.gguf> <out.gguf> --quant Q4_K_M`.

### home-llm retrain (v18)

Retraining the v18 champion on the home-llm prompt format exports training views with
`training/scripts/export_llamafactory_view.py --config training/configs/render_homellm_v18.yaml`
(`prompt_format: homellm` renders the home-llm system prompt, plain tool names, and
`strict: true` tool schemas). The champion v18 recipe retrain used `--merge-views
--accum 18 --cutoff 8320`: one home-llm row is 8250 tokens, so the cutoff must cover
the longest row.

Artifact: `/srv/llm/lfm/runs/sayso-promotion/SaySo-LFM-v18-homellm-350M-Q4_K_M.gguf`
(run dir `v350m-v18-homellm-merged-full`), measured on the 530-case promotion suite
with the SaySo scorer, Q4_K_M on llama.cpp b13024 Vulkan.

On the home-llm harness at temp 0.1: Home-FunctionGemma-270m Q8_0 scored 66/530,
SaySo LFM v18 untrained on the format 104/530, and v18 retrained on the home-llm
format 424/530. Matched at temp 0: the native v18 champion on its own SaySo prompt
(`evals.cli` endpoint) scored 394/530 versus 423/530 for the home-llm retrain (57
wins, 28 losses); scorer flags and tool-contract checks decide no case in either
run. Mapping plain tool names for native (as the harness does) gives 401 (+7, all
script calls); excluding script and unavailable cases gives 385 vs 404. One training
seed per format. The home-llm format has no satellite area: 8 wrong_target_area
flags vs 0 for native.

### Champion v20

`eval.champion` in `training/configs/training_baseline.json` is SaySo LFM v20 350M Q4_K_M
(`prompt_format: compact`, release `model-v5`, promoted by manual override 2026-12-09): 447/530 on
the promotion suite versus 421 for the v18 champion (47 gains, 21 losses), context 15/16 versus 14,
8 `wrong_target_area` flags versus 0. v18 is its `previous_champion`. Details in
[training/TRAINING_LOG.md](training/TRAINING_LOG.md).

### Compact prompt contract (generator)

`GENERATION_CONFIG` points at `training/configs/generation/full_sft_v18_compact.yaml`
(`prompt_format: compact`, contract tag `compact_v2`). Generation draws the same sayso corpus as a config without
`prompt_format`: every generation-time decision (area-slice classification that reads the Area context,
token-budget fast path, dedup, allocation) sees the sayso `Static Context` rendering, and
`./sayso generate` converts rows to the home-llm prompt only at emit, via
`homellm_format.homellm_training_row` (the vendored SaySo's `sayso_contract.compact_prompt`, SaySo PR #244,
pinned `f186ba3`): persona `You are 'Al', ...`, `Devices:`, no-area lines, `## Area: X` groups, the
pinned date line, and `User instruction:`; messages are `[system, user]` with no Area context block, and
tools are plain names via `plain_tool_specs`. The device list keeps the v18 training shape (context
entities included, calendar/script domains excluded, states rendered `unknown`), which differs from
SaySo eval goldens (raw entities) by user decision. Emitted compact rows carry `metadata.contract: compact_v2`,
and `validate_emitted_row` checks the emitted rows against `ALLOWED_HASS_TOOLS`.
Sayso-format configs (`prompt_format` absent or `sayso`) are
unchanged. Invariant 18 in [docs/PIPELINE.md](docs/PIPELINE.md) records the contract.
`training/compact_format.py` and the `prompt_format: compact` export hook stay for the in-flight
provenance of `render_compact_v18.yaml`; do not pass that render config to a compact corpus.

Pipeline evals use the generation config's `prompt_format` for the candidate and the champion record's
`prompt_format` (default `sayso`) for the champion. `training_paths.configure()` registers the SaySo
integration modules without Home Assistant.

## Generator analysis tools

Run from `sayso-training/`. `check_reference_balance.py` and `blind_label_check.py` run under plain `python3 -I`. `build_intents_dev.py` and `build_wording_pile.py` import the generator: activate `training/.venv` and set `PYTHONPATH` from `training_paths.py`.

Reference balance per capability, or per tool with `--by tool`. The three gate flags exit 1 when a cell is below its threshold; none has a default, so a run without them only prints the table:

```bash
python3 -I training/scripts/check_reference_balance.py <corpus>.jsonl --by tool --json <out>.json
python3 -I training/scripts/check_reference_balance.py <corpus>.jsonl --min-nonverbatim-share 0.5 --min-act-share 0.5 --min-cell-rows 20 --min-key-nonverbatim-share 0.2
```

`--min-act-share` applies only to cells with at least `--min-cell-rows` rows.

Intents dev set. It is built from the OHF-Voice/intents `tests/en` cases (CC-BY-4.0) and is written to `--out`; it is not copied into the repository. The generator already uses the same project's sentence templates as seed wording (`generators/ohf.py`), so this set measures Home Assistant's own grammar with unseen device names, not unseen wording:

```bash
PYTHONPATH=$(python training_paths.py) python training/scripts/build_intents_dev.py --intents <intents-checkout> --out <out-dir>
```

The intents dev set must be scored by whether the same devices and values are affected, because Home Assistant's labels and SaySo's differ in optional arguments.

Blind label check. It sends rendered prompts of sampled corpus rows to a teacher model and reports agreement with the gold labels:

```bash
python3 -I training/scripts/blind_label_check.py <corpus>.jsonl --endpoint <base-url> --model <teacher> --api-key-env <ENV_VAR> --sample 200 --out <out>.jsonl
```

The blind label check's target and exact agreement rates are sensitive to the same differences, and its act-versus-text rate is the dependable number.

For Anthropic models on the OpenAI-compatible endpoint (`https://api.anthropic.com/v1`), use `claude-sonnet-5-5` for blind label auditing; no profile flags are required beyond the standard audit flags. The `--profile` setting defaults to `auto`: when the endpoint hostname is Anthropic's (`anthropic.com` or a subdomain, or `claude.com`/`*.claude.com`), the request omits `temperature`/`top_p` (omitting them is required for current Anthropic models), never sends `response_format` (Anthropic's OpenAI-compatible layer rejects it), and defaults `--max-tokens` to 4096 because the endpoint requires it. Anthropic requests also rewrite tool schemas the endpoint rejects: for a tool `parameters` schema with a top-level `anyOf`/`oneOf`/`allOf` (the v22 corpus's `HassStartTimer`/`HassDecreaseTimer` schemas), only those top-level composition keywords (plus an original top-level `$ref`, when present) move into a `$defs` entry and are re-applied through a root-level `$ref`; `type`, `properties`, `required`, and every other root constraint stay in place, tool names and inputs are unchanged, and the row's stored tools are untouched; non-Anthropic requests send the stored schemas unchanged. Bearer auth works as with any OpenAI-compatible server. Non-Anthropic endpoints keep the previous request unchanged (`temperature: 0`, no `max_tokens` unless asked). Use `--profile default` to force the old request shape against a custom proxy that accepts it, or `--profile claude` to force Anthropic-compatible settings against a mock or custom proxy.

Adversarial discovery. `--mode discover` sends fixed rule text to a reviewer model (`claude-opus-5-5` for adversarial discovery) and asks it to propose data-only counterexamples against the generator: typed, bounded synthetic slot inputs, never rendered rows, code, or commands. The script validates each candidate against the pinned capability registry (`capability`, `operation` must be a trainable operation, `index`/`attempt`/`home_size` are bounded integers), then runs the real generator entry point (`row_generation.generate_row`, as `training/tests/test_generator_label_audit.py` uses it) with the local recipe, and checks every rendered row with the repository's own post-render validation: `validate_serialized_row` (hard gates, including the script-tool exception) plus the pipeline's row rejection (fuzzy-eval overlap, quality overlap, unsupported calls, tool contract). A candidate is `confirmed` only when the actual generator output reproducibly disagrees with those local checks; model disagreement alone is never confirmation. Invalid inputs, generator rejections, and evaluation errors are kept separately as `suspected` with the reason. Generated cases use the recipe's synthetic home only, and `discover` refuses any recipe with `synthetic_only: false`, so this audit never reads real homes (the default `training/configs/generation/smoke.yaml` is synthetic-only); the tool never writes corpora, gates, or gold sets:

```bash
python3 -I training/scripts/blind_label_check.py --mode discover --endpoint https://api.anthropic.com/v1 --model claude-opus-5-5 --api-key-env ANTHROPIC_API_KEY --budget 8 --proposals <proposals>.jsonl --confirmed <confirmed>.jsonl --suspected <suspected>.jsonl --clusters <clusters>.json
```

`discover` needs the generator dependencies (`PyYAML`, `jsonschema`, `transformers` tokenizer for the token-budget gate); use the training venv from the setup section above. The default rule text is the repository's own `generators/audit.py`, `adapters/schema.py`, and `generators/validation.py` sources; `--rules <file>` can be repeated to select other fixed sources explicitly. Output paths are rejected if they alias each other or any input, including the recipe and the default rule sources resolved from the repository root regardless of the current working directory. Candidates beyond `--budget` are capped before validation. A failed or unparseable API response exits 1, reports the provider `finish_reason` when the endpoint supplied one, and leaves existing case files untouched.

Artifacts: `--proposals` holds every candidate with its local verdict (`clean`, `confirmed`, `input_invalid`, `generation_rejected`, `evaluation_error`); `--confirmed` holds only reproducible violations, each record carrying a stable `case_id` (sha256 of the canonical case), the observed defect signals, the generator slot input, the recipe path and seed, and the exact rendered row; `--suspected` holds everything the local checks could not confirm and why; `--clusters` groups case ids by the local failure reason. A confirmed case is evidence for review, not an automatic fix: review it by hand, fix the generator independently, then replay. The audit model stays independent of implementation fixes.

Regression replay. `--mode replay` re-runs preserved confirmed-case artifacts offline, with no API call and no credentials, by re-running the real generator on each stored slot input and re-checking the output with the current validators. Exit is 0 when every case is resolved, 1 when any case still reproduces (`persistent`) or an artifact is unusable (`error`), and 2 when the validators, input file, or output paths cannot be used; malformed or tampered artifacts are reported as `error`, never silently treated as resolved:

```bash
python3 -I training/scripts/blind_label_check.py --mode replay --cases <confirmed>.jsonl --out <replay-report>.jsonl --clusters <replay-clusters>.json
```

The report records each case as `persistent`, `resolved`, or `error` with the current defect signals or generator rejection, so the discover, review, independent fix, replay loop repeats until replay exits 0. Replay reruns generation, so a real generator fix resolves a persistent case without touching the preserved artifact. Replay rejects artifacts whose `seed` no longer matches the recipe seed (seed drift) or whose recipe is not `synthetic_only`, and validates stored slots exactly as discovery does, so drifted or malformed artifacts surface as `error` instead of regenerating.

Real-shape recipe. The recipe key `real_shape_rate` (default `0.0`, off; default output is unchanged) makes device lists look like real homes: an area named Bedroom, names ending in ` 2`, appliance-named switches, and model-style names. It changes device lists only. It does not reach the `grounding.py` or `shared_alias.py` homes. Area-less entities and duplicate names are not added. The variant `training/configs/generation/full_sft_v18_compact_real_shape.yaml` is the compact v18 recipe with `real_shape_rate: 0.5`:

```bash
./sayso generate --config training/configs/generation/full_sft_v18_compact_real_shape.yaml
```

Value templates. `write --values` writes `{value}` templates for the six value operations (`--ops` selects among them). Value templates need a pile built this way; the pinned `wording_v2` pile has none, so current recipes are unchanged:

```bash
PYTHONPATH=$(python training_paths.py) python training/scripts/build_wording_pile.py write --url <base-url> --model <writer> --values --out <pile>.jsonl
```

Piles merge. `merge` combines wording piles into one with a manifest:

```bash
PYTHONPATH=$(python training_paths.py) python training/scripts/build_wording_pile.py merge --piles <pile-a>.jsonl <pile-b>.jsonl --out <merged>.jsonl --manifest <manifest>.json
```

The recipe `training/configs/generation/full_sft_v18_compact_pile_v3.yaml` is the compact v18 recipe pinned to the pile `training/configs/piles/wording_v3.jsonl`, wording_v2's templates plus value templates.

## Generation gates and snapshot backup

`./sayso generate` snapshots the working tree to `refs/sayso/snapshots/<tree>` and runs the fast
tests and the golden generator test against that snapshot. The contract is invariants 12–17 in
[docs/PIPELINE.md](docs/PIPELINE.md):

- A fast-test failure always stops generation.
- Golden drift stops generation.
- Changes to the protected gate files (`training/tests`, `training/generators/validation.py`,
  `training/preflight.py`, `evals/config/gates.yaml`, `training/dataset_gates.py`, `sayso`) since the
  last promoted dataset also stop it.
- `promote-dataset` regenerates the candidate in a separate checkout and requires a byte-for-byte
  match; `train` refuses unless the candidate reproduced and its input fingerprint still matches.

Flags for `./sayso generate`:

- `--config <path>` generates from a recipe other than `GENERATION_CONFIG`
  (`training/configs/generation/full_sft_v13.yaml`). Use a reviewed, versioned recipe under
  `training/configs/generation/`.
- `--accept-drift "<reason>"` accepts golden drift or protected gate-file changes for this candidate.
  The reason must be non-empty. Gate-file changes save the diff as
  `training/datasets/candidates/<run_id>.gate-diff.patch`. Use the flag only after reviewing the
  change and stating what changed and why the new output is wanted.

`scripts/backup-snapshot-refs.sh` runs on the dev machine. It fetches `refs/sayso/*` from the llm VM
clone (`SAYSO_VM_REPO`, default `LLM@192.168.1.76:ajax-optimization`) into the local `refs/sayso/*`,
then pushes `refs/sayso/*` to `origin`. It does not touch branches and does not force-push. Run it
periodically, for example from cron (the ssh key must work without a prompt):

```bash
*/30 * * * * cd /path/to/ajax-optimization && sayso-training/scripts/backup-snapshot-refs.sh >> "$HOME/Library/Logs/sayso-snapshot-backup.log" 2>&1
```
