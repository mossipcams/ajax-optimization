# Ajax Optimization

Production now serves **Qwen4-35B-A3B unsloth UD-IQ4_XS-d2t-mtp1207** (official Qwen4 MTP update on the draft-vocab-trimmed UD-IQ4_XS) on llama.cpp Vulkan (image `sayso/llama.cpp:b13024-d2t-fuse-vulkan` = upstream build b13024 plus `patches/0021` and `patches/0022`), on a single AMD RX 7900 XTX. See the 2026-12-04 through 2026-12-08 entries in `docs/RESULTS.md`.

The prod right before the Qwen4 switch was Qwen3.8-27B-pi on llama.cpp Vulkan (2 slots, unified 163840 context, q8_0 KV); that is the rollback target above. Before it, prod from 2026-12-02 until about 2026-12-03 was Inkling-2-Mini (pi-adapted) on the Nib engine (Chromadera/nib v0.4.1 plus
`patches/0011`-`0016`) with a DFlash 2 drafter on ROCm, before Qwen3.8-27B-pi returned. Earlier stacks are kept as history and describe previous production, not the current one: Swift-1.5 Qwen3.8-27B Q4_K_M + MTP draft + ngram-mod on RADV.
The repository also hosts [SaySo training and wake tooling](sayso-training/README.md). `sayso-training/training/scripts/blind_label_check.py` covers SaySo corpus label auditing with Claude Sonnet, read-only adversarial discovery of generator counterexamples with Claude Opus, and offline replay of preserved confirmed cases after an independent fix; commands and artifact meanings are in `sayso-training/README.md`.

Serving goal: maximum decode tok/s inside a fixed layout. Current layout: 4 slots sharing a unified 262144-token context (64K per slot, `--kv-unified`), q4_0 K/V cache (target and MTP draft), all layers on GPU, since 2026-12-10 about 5:20 PM CT. The GPU-only rule holds except explicit user-approved exceptions: the n-gram/Engram table (`per_layer_token_embd`) and the prompt cache stay in host RAM (the n-gram table via `--override-tensor per_layer_token_embd=CPU --lazy-mode on`). Qwen3.8-27B-pi ran 2 slots sharing 163840; Inkling-2-Mini on Nib and Swift-1.5 used 1 slot with the full 163840 context.

## Current prod layout (Qwen4-35B-A3B)

Since 2026-12-04 5:46 PM CT; since 2026-12-10 about 5:20 PM CT the layout is 4 slots sharing a unified 262144-token context (64K per slot) with q4_0 K/V cache (target and MTP draft). Image `sayso/llama.cpp:b13024-d2t-fuse-vulkan` (upstream llama.cpp b13024 plus `patches/0021-qwen4exp-mtp-d2t.patch` and `patches/0022-vulkan-hc-post-sigmoid-scale-fusion.patch`); the b12977 `ggml-b12977-vulkan` image is history in the 2026-12-04 entry of `docs/RESULTS.md`. Weights: model dir UD-IQ4_XS-d2t-mtp1207, a draft-vocab-trimmed copy of Qwen4-35B-A3B unsloth UD-IQ4_XS with the official Qwen4 MTP weights grafted in — a 19.1 GiB GPU shard plus a 10.7 GiB n-gram/Engram table shard. VRAM 23271 MiB at load.
Host profile `/srv/llm/sayso/scripts/llm-host/profiles/qwen4-35b-a3b.yml`, activated by the symlink `/srv/llm/run/llama-compose.active`, then `gpu serve`:

```bash
ln -sfn /srv/llm/sayso/scripts/llm-host/profiles/qwen4-35b-a3b.yml /srv/llm/run/llama-compose.active
gpu serve
```

Rollback to the previous Qwen3.8-27B-pi profile:

```bash
gpu stop
ln -sfn /srv/llm/sayso/scripts/llm-host/profiles/qwen3.8-27b-pi.yml /srv/llm/run/llama-compose.active
gpu serve
```

Key layout flags: `--override-tensor per_layer_token_embd=CPU`, `--lazy-mode on` (the n-gram table stays in host RAM, an explicit user-approved exception to the GPU-only rule), `--no-mmproj`, `-ngl 99`, `-fa on`, q4_0 KV (main and draft), `--ubatch-size 256`, `--ctx-size 262144 --parallel 4 --kv-unified`, `--ctx-checkpoints 8`, `--cache-ram 4096`, `--backend-sampling`. Speculative decoding, sampling defaults, and the `chat_template.pi.jinja` effort mapping are in the 2026-12-04 through 2026-12-07 entries in `docs/RESULTS.md`.

## Optional Muse Glimmer 1.5 30B profile (not active)

Optional inference profile `/srv/llm/sayso/scripts/llm-host/profiles/muse-glimmer-1.5-30b.yml`. Prod remains `qwen4-35b-a3b-ora.yml`. Model dir `/srv/llm/nvme/models/muse-glimmer-1.5`: Meta `meta-models/Muse-Glimmer-1.5-30B-GGUF` file `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (14.6 GiB) plus `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, a DFlash-2 drafter (1.75 GiB); no mmproj (`--no-mmproj`). Layout `--ctx-size 262144 --parallel 4 --kv-unified`, f16 KV, 21.0 GiB VRAM, tools 6/6. Speculative decoding: `--model-draft <drafter> --spec-type draft-dflash --spec-draft-n-max 3`. Sampling temp 1.0, top_p 0.95, top_k 64, `--reasoning-effort high`. Chat template `chat_template.pi.jinja` is Meta's template with Pi efforts minimal/none/off mapped to low (the stock template raises on anything but low/medium/high/xhigh). Measured results in `docs/RESULTS.md`.

Switch to it:

```bash
gpu stop
ln -sfn /srv/llm/sayso/scripts/llm-host/profiles/muse-glimmer-1.5-30b.yml /srv/llm/run/llama-compose.active
gpu serve
```

Back to prod: the same commands with `/srv/llm/sayso/scripts/llm-host/profiles/qwen4-35b-a3b-ora.yml`.

## Layout

| Path | What |
|---|---|
| `patches/0001-*.patch` | Vulkan changes on upstream llama.cpp `d280808f5`: scalar flash-attention (FA2) tuning and GQA **token packing**. Also carries a small unrelated `qwen35*.cpp` reshape change that the prod image was built with. |
| `patches/0002-*.patch` | `test-backend-ops` cases for the Qwen decode/verify shapes (perf + correctness). |
| `patches/0011-nib-v0.4.0-server-auth-slots.patch` | Nib: API key auth (`NIB_API_KEY`) and `GET /slots`. Full diff against Nib 67290a3. |
| `patches/0012-nib-retry-and-last-turn-reuse.patch` | Nib: identical retry starts from the slot-0 restore point. Full diff against Nib 67290a3; cumulative, contains 0011. |
| `patches/0013-nib-ngram-draft.patch` | Nib: prompt-lookup n-gram drafts, rejected, off in prod (`NIB_NGRAM=0`). Full diff against Nib 67290a3; cumulative, contains 0012. |
| `patches/0014-nib-park-conversation.patch` | Nib: single parked conversation in VRAM on slot-0 eviction. Full diff against Nib 67290a3; cumulative, contains 0013. |
| `patches/0015-nib-multi-park.patch` | Nib: up to `NIB_PARK_MAX` parked conversations in a shared VRAM pool (superseded by 0016). Full diff against Nib 67290a3; cumulative, contains 0014. |
| `patches/0016-nib-faster-rounds.patch` | Nib: faster speculative rounds plus the opt-in `NIB_STAGE_PROF=1` stage timer (needs `--no-graph`); cumulative, contains 0015; prod. |
| `patches/0021-qwen4exp-mtp-d2t.patch` | Qwen4-exp MTP d2t (draft-to-target remap) for the embedded MTP layer, on upstream b13024. Used by the prod image; required by model dir UD-IQ4_XS-d2t. |
| `patches/0022-vulkan-hc-post-sigmoid-scale-fusion.patch` | Vulkan 3-op SIGMOID->SCALE->DSV4_HC_POST fusion, a port of upstream CUDA commit a8fd0643e. Used by the prod image. |
| `tools/dump_h.cpp` | Dumps the target model's pre-norm hidden states per token (`h_nextn`). Groundwork for an MTP-head fine-tune; not used in serving. |
| `compose/llama-compose.yml` | Production llama-server config (flags, image, sampling defaults). |
| `bench/` | Bench and profiling scripts (see below). |
| `bench/d2t_token_freq.py` | Counts token frequencies in Pi-session logs to pick the draft-vocabulary shortlist (UD-IQ4_XS-d2t). |
| `bench/d2t_trim.py` | Rewrites a GGUF shard to trim the draft lm_head to the shortlist and add the d2t i32 tensor. |
| `bench/gguf_merge_gate_up.py` | Merges MoE expert gate/up tensors into `ffn_gate_up_exps` (experiment, not adopted). |
| `docs/RESULTS.md` | Measurements, what worked, what was rejected. |
| `sayso-training/` | Imported SaySo training, generation, and wake tooling; shared runtime code comes from its pinned `vendor/SaySo` submodule. |

Initialize the shared SaySo checkout with
`git submodule update --init sayso-training/vendor/SaySo`.
The imported `sayso-training/scripts/llm-host/llama-compose.yml` overlaps
`compose/llama-compose.yml`; these configurations have not been merged.

## Reproduce the Nib build

```bash
git clone https://github.com/Chromadera/nib && cd nib
git checkout 67290a3
git apply ../ajax-optimization/patches/0016-nib-faster-rounds.patch
```

Build in the `sayso/nib-dev:7.2.1` ROCm container with `-DGPU_TARGET=gfx1100`. Patch 0016 is cumulative, so it alone
brings in 0011-0015. Runtime env vars:

- `NIB_PARK` — parked conversation cache; `0` disables it.
- `NIB_PARK_MAX` — parked conversations held at once (prod `2`; default 4, max 16).
- `NIB_PARK_MIN_TOKENS` — conversations under this many tokens are not parked (default `4096`).
- `NIB_PARK_MIB` — cap on the park pool in MiB, applied on top of free VRAM minus 768 MiB.
- `NIB_NGRAM` — prompt-lookup n-gram drafts (prod `0`).
- `NIB_STAGE_PROF` — per-stage round timer, printed to the log; opt-in, needs `--no-graph` (prod unset).

## Repository checks

Run `pre-commit install` once per clone. The hooks in `.pre-commit-config.yaml`
run `checks/no_comments.py` (pre-commit), `checks/attribution.py` (commit-msg),
gitleaks, and `check-added-large-files` (1 MB limit). `.github/workflows/agent-contract.yml`
reruns them on PRs. Tests for the checks live in `checks/test_checks.py`.

## Reproduce the kernel change

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout d280808f5
git apply ../ajax-optimization/patches/0001-vulkan-fa2-and-gqa-token-packing.patch
git apply ../ajax-optimization/patches/0002-test-backend-ops-qwen-fa-cases.patch
docker build -f .devops/vulkan.Dockerfile --target server -t sayso/llama.cpp:d280808-fa2pack .
```

`GGML_VK_FA_TOK_PACK=1` disables token packing at runtime; `=N` forces N tokens per tile.

## Benchmarks

Everything runs on the GPU host inside a lock turn (`gpu run <label> -- <cmd>`); prod is stopped for the duration.

- `bench/knobbench.py` — SOLO and PAIR (two streams, ~30k depth each) decode at a fixed depth.
- `bench/fapack_ab.sh`, `bench/fa2rebase.sh` — A/B two images, alternating.
- `bench/fa_perf.sh` / `bench/fa_correctness.sh` — flash-attention microbench and CPU-reference check in a `test-backend-ops` container (needs the tests build, see `patches/0002`).
- `bench/pairprof.sh`, `bench/soloprof.sh` — per-op Vulkan timings (`GGML_VK_PERF_LOGGER`).
- `bench/mtp_ab.sh`, `bench/quant_ab.sh`, `bench/slotbench.sh`, `bench/specbench.sh`, `bench/cachebench.sh` — draft head, quant, slot layout, speculative and cache experiments.

Paths in the scripts (`/srv/llm/...`) are the GPU host's; adjust for another machine.

## GPU power cap

The `llm` VM's RX 7900 XTX allows 294–327 W. Its cap was set by hand to
294 W (the minimum) on 2026-10-05. No tok/s impact has been measured.
`host/gpu-power-cap.service` persists this cap at boot after module loading and
udev device initialization, using the VM's fixed
`/sys/class/drm/card0/device/hwmon/hwmon0/power1_cap` path (values in microwatts).

To install and enable it, run from a checkout on the `llm` VM:

```bash
sudo install -m 0644 host/gpu-power-cap.service /etc/systemd/system/gpu-power-cap.service
sudo systemctl daemon-reload
sudo systemctl enable --now gpu-power-cap.service
```

To revert, disable the unit and write `0` to restore the default cap (stopping
the unit also writes `0`):

```bash
sudo systemctl disable --now gpu-power-cap.service
sudo sh -c 'echo 0 > /sys/class/drm/card0/device/hwmon/hwmon0/power1_cap'
```
