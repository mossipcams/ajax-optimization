# AGENTS.md

Shared repository contract for coding agents working in Ajax Optimization. Keep
this file concise, durable, and independent of any one harness. The rules below
mirror the Ajax repository's `AGENTS.md` where they apply outside that codebase.

## Scope and instruction priority

Follow instructions in this order:

1. Explicit user instruction.
2. This `AGENTS.md`.
3. `README.md`, then `docs/RESULTS.md` for measured results and rejected ideas.
4. Existing source, patches, and scripts.
5. Generated summaries or prior plans.

When instructions conflict, preserve the safest behavior and identify the
conflict. The active agent remains responsible for investigation, engineering
decisions, review, and verification, including delegated work.

Before editing, inspect the relevant files. Treat source, patches, and scripts
as authoritative over generated summaries.

## RTK

Use RTK for the shell commands its guidance covers when it is available. RTK and
local-machine-only files must never be required for repository correctness or remote agents (GitHub CI runs without them).

## Repository scope

This repo holds the llama.cpp serving configuration, Vulkan kernel patches, and
benchmarks for Qwen4-35B-A3B on a single RX 7900 XTX, plus SaySo training and wake
tooling in `sayso-training/`. The serving goal is maximum decode tok/s inside a
fixed layout.

Serving-only hard constraints unless the user says otherwise:

- Keep the prod layout of 2 slots sharing one unified 196608-token context
  (`--parallel 2`, `--ctx-size 196608`, `--kv-unified`). Propose layout changes;
  never apply them. The prod profile lives on the GPU host
  (`/srv/llm/run/llama-compose.active`), not in this repo.
- GPU-side changes only: no CPU or RAM offload of layers, KV or experts; the one
  approved exception is the n-gram table (`--override-tensor per_layer_token_embd=CPU`)
  and the prompt cache (`--cache-ram 4096`) in host RAM. Do not add or optimize
  other host-side work; if a GPU bottleneck traces to CPU-bound host code, name
  it and stop.
- Apply a measured tok/s win directly (back up, restart through the GPU lock,
  verify), and report what it costs. Do not ask the user to arbitrate secondary
  trade-offs.

## SaySo training

- `sayso-training/docs/PIPELINE.md` is the canonical pipeline; do not
  deviate from its invariants without explicit user approval.
- SaySo model training design lives in
  `sayso-training/docs/SAYSO_LFM_TRAINING_PLAN.md`; wake-word training has its
  own `sayso-training/docs/SAYSO_WAKE_WORD_TRAINING_PLAN.md`. The model target
  is `LFM2.5-230M-Base` with schema-conditioned function calling.
  `ALLOWED_HASS_TOOLS` validates the pinned training contract only — it does
  not define runtime support.
- Do not expand corpora past the reviewed `sayso-training/evals/cases/`
  and training gold sets.
- `--accept-drift` needs a real reason (what changed and why the new output is wanted), and gate code (`sayso`, `training/dataset_gates.py`, tests, the golden snapshot, validation gates) is never edited to make a run pass.
- Training and wake tooling runbooks are summarized in
  `sayso-training/README.md`.
- Before opening a pull request, and before pushing new commits to an open pull
  request, that touches `sayso-training/`, run
  `sayso-training/scripts/ci-local.sh --remote <llm VM>` (full suite on the merge
  with current `origin/main`, exact CI pins; heavy runs go to the llm VM, not the
  Mac). Push only when it prints `local-ci: PASS`. After pushing, run
  `sayso-training/scripts/ci-local.sh --post` so the PR shows the `local-ci`
  status. GitHub CI runs only the light fast job and is not the verification gate.

## GPU host safety

- Every GPU job runs inside a lock turn: `gpu run <label> -- <cmd>`. Prod
  `llama-server` is stopped for the turn and restarts on its own afterwards.
- Never run a test server alongside prod. Put `docker rm -f` for test containers
  in a `trap`.
- A rejected or interrupted `ssh` command keeps running on the host. Run
  `docker ps -a` and check for stray `gpu run` jobs before starting anything.
- Deploy scripts and compose changes by writing a temp file and `mv` (atomic
  rename). Back up the previous file first. Never overwrite a script in place
  while a job that runs it is active.
- Benchmark from real workload shapes (about 30k depth, single stream; prod has one slot),
  alternate A/B images, and quote medians; sampled runs swing +/-10%.

## Universal safety

- Make the smallest safe change that satisfies the request and preserve existing
  behavior unless the task explicitly changes it.
- Do not weaken, delete, skip, or rewrite tests or benchmark assertions merely to
  make a change pass. Fix implementation failures rather than weakening checks.
- Do not claim validation passed unless the command actually ran and passed.
  Never hide failed commands; report failures and skipped checks with reasons.
- Do not add generated code or lockstep rewrites unless the task requires them.
- Update `README.md` and `docs/RESULTS.md` when behavior, commands, results, or
  workflows change.
- Run `pre-commit install` once per clone. The hooks reject code comments,
  attribution trailers (Co-Authored-By, Generated with ...), secrets, and files
  over 1 MB; the agent-contract CI workflow repeats these checks on every PR.
  Never bypass them with --no-verify.
- Do not force-push (blocked on main by the protect-main ruleset and in the
  Claude/Codex/Cursor project permissions). Reference secrets by environment
  variable name only.

## Simplicity and reuse

- You are not going to need it: do not add features, abstractions, configuration,
  or dependencies for hypothetical future needs. Implement only what the current
  task requires.
- Prefer reusing existing code over writing a new equivalent. Search before you
  write.

## Delegation

The local agent does the work; the frontier agent orchestrates. All
exploration, implementation, testing, diagnosis, and reporting go through the
Ajax Model Router: call the `model-router` skill, which emits one `EXECUTION`
decision (agent, model, risk, scope, verify, fallback). The selected local
delegate runs the full loop inside that scope: explore, implement, test,
diagnose failures, and report. The frontier agent reviews the actual delta and
report and accepts or rejects it. It does not explore the tree, implement,
test, diagnose, commit, push, or open pull requests itself. A delegate report
is evidence, not approval. Live-host operations (running benchmarks, deploying
to the GPU host) are not repository writes and do not need delegation.

Never spawn native harness subagents (Cursor Task, best-of-n, Claude/Codex/Pi
task children) for any work. A delegate must run in-process. The Agent tool is
denied in `.claude/settings.json`, but pi has no permission system, so the rule
stays binding everywhere. When the delegate
fails, re-route through the router; do not take over. Do not duplicate model
rankings or exact model IDs in this file.

Up to three subagents (delegates) may run concurrently through the Ajax Model
Router. Serialize dependent work, overlapping writes, and GPU jobs; give each
writable path one owner at a time.

Exception: when the orchestrator harness is pi, do not delegate — run the full loop in-process — unless explicitly told to delegate for that request.

Only an explicit user approval to bypass delegation for this request lets the
frontier agent run the loop in-process (explore, implement, test, diagnose,
report, commit, push, open pull requests). That approval is per-request; it
does not change the default, and silence or a delegate failure is not approval.

When the user asks to create a PR, the selected delegate runs the repository's
local verification gate (the checks in this file's 'Verification and
reporting' section), commits, pushes, and opens the PR with `gh pr create`; the
orchestrator reports the PR URL after reviewing the delta. After an explicit
bypass, the frontier agent does that same PR path in-process. Delegates must not
merge, rebase, force-push, or switch branches unless the user explicitly
authorizes that behavior.

Every delegated task must be bounded by scope, acceptance criteria,
verification, and stop conditions. The active agent must inspect the actual
delta, confirm scope, and independently accept or reject the result.

## No code comments

Code must never contain comments: no `#` comments or docstrings in `.py` files
and no `#` comments in `.sh` files; a line-1 shebang is the only allowed `#`
line. `checks/no_comments.py` enforces this on changed files in pre-commit and
CI, so editing a file means removing its existing comments. If a change seems to
need a comment, restructure or rename instead.

## Verification and reporting

Evidence that a change works is required. Prefer focused verification first,
then the strongest practical broader check for the risk: the FA correctness
harness (`bench/fa_correctness.sh`), the microbench (`bench/fa_perf.sh`), and an
end-to-end SOLO/PAIR A/B (`bench/fapack_ab.sh`). For `sayso-training/` changes,
the gate is `sayso-training/scripts/ci-local.sh` (see SaySo training above).

If validation cannot run because of missing tools, environment limits, time, or
unrelated failures, report the exact command and result. Final reports must say
what changed, list verification and its results, disclose failed or skipped
commands, and state remaining risks or follow-up work. Do not claim the
repository is clean unless status was checked.

Give user-facing times in 12-hour US Central time (e.g. "5:30 PM CT"), not
UTC or 24-hour. Convert UTC log/server timestamps (CST = UTC-6, CDT = UTC-5);
raw UTC can stay inside commands and logs.

## Stop conditions

Stop and request direction before an unapproved change that would:

- delete user data or perform another materially destructive action;
- change the slot or KV layout, or add CPU/RAM offload;
- expose a service publicly or change authentication/security assumptions;
- reset or reboot the GPU host or stop training jobs running on it;
- perform a large rewrite not explicitly requested.

Do not stop for routine, bounded work unless the user requested an approval
gate.

## Maintaining this contract

Keep one root `AGENTS.md`. Retain here only rules needed for nearly every task;
put measured results in `docs/RESULTS.md` and runbooks next to the scripts they
describe. Do not place shared requirements only in harness-specific
configuration.
