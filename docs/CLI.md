# Seppia CLI & Environment Variable Reference

Complete reference for all `seppia` subcommands, CLI flags, aliases, profiles, warmup presets, and `SEPPIA_*` environment variables.

> **Precedence:** CLI flags always override `SEPPIA_*` environment variables, which override GPU profile defaults.
> **Help output:** `seppia <command> --help` shows common flags; `seppia <command> --help-all` lists every flag including advanced options.
> **Parsing conventions:**
> - **Options** accept `--flag VALUE` or `--flag=VALUE` (underscore variants like `--vram_budget` normalize to kebab-case `--vram-budget`). Use `--` to end option parsing and treat remaining tokens as positional arguments.
> - **Toggles** accept `on`/`off`/`1`/`0`/`true`/`false` (plus `auto` where supported); bare `--flag` enables `on` and `--no-<flag>` aliases `off`.
> - **Byte sizes** (`SIZE`) accept decimal numbers with binary suffixes: `b`, `k`/`kb`/`kib` (`1024`), `m`/`mb`/`mib` (`1024^2`), `g`/`gb`/`gib` (`1024^3`), `t`/`tb`/`tib` (`1024^4`), case-insensitive (e.g. `512m`, `16gb`, `1.5gib`). Canonical byte-budget flags require an explicit unit suffix (bare non-zero integers are rejected so `4096` is never misread as 4 KiB).
> - **Boolean env vars** accept `1`/`0`, `true`/`false`, `on`/`off`, `yes`/`no` (or any non-zero/zero integer).

---

## 1. Subcommands & Global Options

Usage: `seppia <command> [MODEL] [options]`

### Subcommands

| Subcommand | Purpose |
|---|---|
| `serve` | OpenAI-compatible (`/v1/chat/completions`, `/v1/responses`), Anthropic-compatible (`/v1/messages`) HTTP/SSE server and offline built-in chat UI (`/`) |
| `warmup` | Prefill an agent system prompt + tool schemas once and park the KV cache on NVMe for instant Turn-1 restore |
| `suffix-build` | Build a read-only mmap Tier-2 suffix drafting corpus (`.bin`) from OpenCode / Claude Code history or local files |
| `bench` | End-to-end throughput and `llm-serving-bench` v3.3 benchmark runner |
| `ppl` | Exact teacher-forced cross-entropy NLL and perplexity evaluation via `LogitsSession` |
| `validate` | Verify full-vocab logits, greedy generation paths, and speculative decoding invariance |
| `plan` | Dry-run GPU/RAM/NVMe memory planner (reads checkpoint headers only) |
| `doctor` | Inspect build metadata, CUDA GPU capabilities, model sidecars, KV/qcache/suffix caches, and local agent histories |

### Global & Built-in Options

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `-h`, `--help`, `help` | — | — | Show top-level usage or a subcommand's common options and exit |
| `--help-all` | — | — | Show all subcommand options, including advanced options, and exit |
| `-V`, `--version`, `version` | — | — | Print `seppia` version and exit |
| `--` | — | — | End option parsing; treat all following tokens as positional arguments |

---

## 2. Engine & Model Loading Flags

Shared by `serve`, `bench`, `ppl`, `validate`, `warmup`, and `plan`. Flags marked *(advanced)* appear under `--help-all`.

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `MODEL` *(positional)* | `SEPPIA_MODEL`, `SEPPIA_MODEL_PATH`, `SEPPIA_MODELS` | — | Model checkpoint path (Safetensors directory or `.gguf` file), local name under `$SEPPIA_MODELS` (default `~/.seppia/models`, `~/.cache/seppia/models`), or HuggingFace cache repo ID (`org/repo`, `org/repo@rev`, `org/repo/subpath` via `$HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub`). `SEPPIA_MODEL` takes priority over `SEPPIA_MODEL_PATH`; mutually exclusive with `--model`/`--models-config` in `serve` |
| `--device N` | `SEPPIA_DEVICE` | `0` | CUDA device index (`>= 0`) |
| `--profile {auto,3090,4090,5090,none}` *(advanced)* | `SEPPIA_PROFILE` | `auto` | GPU serving profile preset (see [Section 7](#7-profiles--warmup-presets)) |
| `--quant COMP=FMT[,...]` | `SEPPIA_QUANT`, `SEPPIA_DENSE`, `SEPPIA_EXL3_DENSE`, `SEPPIA_DRAFTER_QUANT`/`SEPPIA_DRAFT_QUANT`, `SEPPIA_KV`, `SEPPIA_VISION_QUANT` | Profile default | Repeatable quantization spec (`_` normalizes to `-`); components: `dense`, `exl3-dense` (`exl3_dense`), `drafter` (`draft`), `kv`, `vision` (details below) |
| `--ctx N\|auto\|auto:CAP` | `SEPPIA_CTX` | Profile default | Fixed context tokens (`>= 16`), `auto` (fits free VRAM up to `512000`), or `auto:CAP` (auto-fit capped at `CAP`) |
| `--prefill-chunk N` *(advanced)* | `SEPPIA_PREFILL_CHUNK` | Profile default (`2048` / `4096`) | Prompt tokens processed per prefill chunk (`> 0`) |
| `--vram-budget SIZE\|auto` | `SEPPIA_VRAM_BUDGET` | `auto` | Hard VRAM cap (`0 < SIZE <= 1024gb`, unit suffix required, e.g. `8gb`, `12gb`, `16gb`, `12288mb`), or `auto`/`off`/`none`/`0` for all free VRAM minus safety floor. Excess MoE experts spill to pinned host RAM via the on-device LRU cache |
| `--vram-reserve SIZE\|off` *(advanced)* | `SEPPIA_VRAM_RESERVE` | Auto | Explicit VRAM safety floor override (`unit required`, e.g. `512M`, `1G`, or `off`/`0`; mutually exclusive with legacy MiB alias `--vram-reserve-mib`) |
| `--vram-reserve-mib N\|SIZE` *(advanced)* | `SEPPIA_VRAM_RESERVE_MIB` | Auto | Legacy MiB alias for `--vram-reserve` (bare integer = MiB, or explicit unit) |
| `--moe-host-budget SIZE\|auto\|off` *(advanced)* | `SEPPIA_MOE_HOST_BUDGET` | `auto` | MoE expert bytes kept in pinned host RAM (`unit required`, `auto` fits `--vram-budget`, `off`/`none`/`0` disables; mutually exclusive with legacy MiB alias `--moe-host-mb`) |
| `--moe-host-mb MiB\|SIZE\|auto\|off` *(advanced)* | `SEPPIA_MOE_HOST_MB` | `auto` | Legacy MiB alias for `--moe-host-budget` (bare integer = MiB, or explicit unit) |
| `--spill-mode {auto,hybrid,gpu}` *(advanced)* | `SEPPIA_SPILL_MODE` | `auto` | Spilled-MoE execution mode: `auto` (picks `hybrid` when model/CPU support CPU-in-place miss compute, otherwise `gpu`), `hybrid` (CPU miss compute + GPU LRU), or `gpu` (GPU-only LRU cache) |
| `--lm-head-q6 [on\|off]`, `--no-lm-head-q6` *(advanced)* | `SEPPIA_LM_HEAD_Q6` | `off` | Quantize `lm_head` (`output.weight`) to `Q6_K` at load time to reclaim VRAM for MoE expert slots when the checkpoint head is larger than `Q6_K` (`on/off/1/0/true/false`; bare `--lm-head-q6` sets `on`; `--no-lm-head-q6` aliases `off`; strictly off by default) |
| `--peer-gpus LIST\|off` *(advanced)* | — | `off` | Comma-separated peer GPU indices for Tier-1 expert offload (e.g. `1,2`) |
| `--plan-reclaim CARD:SIZE` *(advanced)* | — | — | Expected reclaimable VRAM per GPU for dry-run planning (`unit required`, repeatable; mutually exclusive with legacy MiB alias `--plan-reclaim-mib`) |
| `--plan-reclaim-mib CARD:MIB` *(advanced)* | — | — | Legacy MiB alias for `--plan-reclaim` (repeatable) |
| `--gpu-plan` | — | `false` | Print dry-run GPU/RAM memory plan and exit without loading weights |
| `--embed-host [auto\|on\|off]`, `--no-embed-host` | `SEPPIA_EMBED_HOST` | `auto` *(memory planner)* | Keep BF16 embedding table in pinned host RAM (`auto` lets the memory planner decide; bare `--embed-host` sets `on`; `--no-embed-host` aliases `off`; accepts `1/0/true/false`) |
| `--max-batch auto\|N` | `SEPPIA_MAX_BATCH` | `auto` | Maximum concurrent batch slots (`auto` or `1..64`) |
| `--cache-isolation {global,tenant,off}` | `SEPPIA_CACHE_ISOLATION` | `global` | KV prefix cache isolation mode |
| `--itl-target-ms N` *(advanced)* | `SEPPIA_ITL_TARGET_MS` | `0` (off) | Target inter-token latency in ms for chunked prefill (`0` disables) |
| `--ple-path PATH`, `--ple PATH` *(advanced)* | `SEPPIA_PLE_PATH` | Auto-discovered | External Qwen4 Per-Layer Embedding (PLE) n-gram table checkpoint path (`--ple` aliases `--ple-path`) |
| `--ple-io {auto,direct,mmap,ram}` *(advanced)* | `SEPPIA_PLE_IO` | `auto` | Qwen4 PLE n-gram table I/O mode (`auto` prefers pinned UVA RAM -> `mmap` -> `direct`; `direct` forces batched async `O_DIRECT` SSD streaming; `mmap` uses OS page cache; `ram` pins in host RAM via UVA) |
| `--ple-cache auto\|off\|SIZE` *(advanced)* | `SEPPIA_PLE_CACHE` | `auto` | Bounded direct-mapped host-RAM cache for `io=direct` SSD-streamed PLE tables (`auto` sizes up to `min(spare/4, 2 GiB, table/4)`, `off`/`none`/`0` disables, bare integer is MiB, or specify a unit like `512mb`/`1gb`) |
| `--extra-weights PATH` *(advanced)* | — | — | Additional weight overlay file or directory (GGUF, Safetensors, or Pack v3; repeatable) |
| `--verify-pack` *(advanced)* | — | `false` | Verify SHA-256 checksums of all mounted Pack v3 archives before loading |
| `--layer-policy SPEC` *(advanced)* | `SEPPIA_LAYER_POLICY` | — | Per-layer dense weight precision override (syntax below) |
| `--quant-override-dir DIR` *(advanced)* | `SEPPIA_QUANT_OVERRIDE_DIR` | — | Directory containing GPTQ INT4 Safetensors per-layer overrides |
| `--kv-grow [on\|off]`, `--no-kv-grow` | `SEPPIA_KV_GROW` | `on` | Elastic CUDA VMM KV cache growth on demand (`on/off/1/0/true/false`; bare `--kv-grow` sets `on`; `--no-kv-grow` aliases `off`) |
| `--prompt-skip [on\|off]`, `--no-prompt-skip` *(advanced)* | `SEPPIA_PROMPT_SKIP` | `on` | Prefill tail-only prompt skip optimization |
| `--multi-slot-spec [on\|off]`, `--no-multi-slot-spec` *(advanced)* | `SEPPIA_MULTI_SLOT_SPEC` | `on` | Multi-slot speculative decoding |
| `--qcache-dir DIR` *(advanced)* | `SEPPIA_QCACHE_DIR` | `~/.cache/seppia/qcache` | Directory for the on-disk quantized dense weight cache (`.qcache`) |
| `--qcache [on\|off]`, `--no-qcache` *(advanced)* | `SEPPIA_QCACHE`, `SEPPIA_NO_QCACHE` | `on` | On-disk quantized dense weight cache (`--qcache on` overrides `SEPPIA_NO_QCACHE=1`) |
| `--cuda-graphs [on\|off]`, `--no-cuda-graphs` *(advanced)* | `SEPPIA_CUDA_GRAPHS` | `on` | CUDA Graph capture and replay (`--cuda-graphs on` overrides `SEPPIA_CUDA_GRAPHS=0`) |

### `--quant` Components & Allowed Formats

Pass one or more comma-separated `COMP=FMT` pairs (flag is repeatable; `_` in component names normalizes to `-`):

| Component | Allowed Formats | Env Var Equivalent |
|---|---|---|
| `dense` | `auto`, `native`, `bf16`, `fp8`, `mxfp8`, `int8`, `int4` *(parser also accepts GGUF/EXL3 storage names: `q4_0`, `q5_0`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `iq4_nl`, `iq4_xs`, `mxfp4`, `exl3`; `mxfp8` uses native `sm_120` cuBLASLt `VEC32_UE8M0` block-scaled FP8 dense prefill and keeps `lm_head` in `fp8`)* | `SEPPIA_QUANT`, `SEPPIA_DENSE` |
| `exl3-dense` *(alias: `exl3_dense`)* | `native`, `q8_0` | `SEPPIA_QUANT`, `SEPPIA_EXL3_DENSE` |
| `drafter` *(alias: `draft`)* | `int4`, `int8`, `bf16` | `SEPPIA_QUANT`, `SEPPIA_DRAFTER_QUANT`, `SEPPIA_DRAFT_QUANT` |
| `kv` | `bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3`, `seal4`, `seal42`, `seal3`, `seal2` | `SEPPIA_QUANT`, `SEPPIA_KV` |
| `vision` | `auto`, `bf16`, `fp8`, `int8`, `int4`, `w4a8` *(alias for `int4`)* | `SEPPIA_QUANT`, `SEPPIA_VISION_QUANT` |

*Native Hugging Face block-128 FP8 checkpoints (such as `Qwen/Qwen4-35B-A3B-FP8`) auto-detect native `fp8_block` MoE experts, FP8 UVA PLE tables, and `tiktoken.model` automatically; set `--quant dense=fp8`, `--quant dense=mxfp8` (Blackwell `sm_120`), or `--quant dense=bf16` to select dense projection precision.*

### `--layer-policy` Syntax

Comma-separated `target:format` entries where `format` is any valid `dense` format name:
- `all:<fmt>` — all dense layers and output head
- `head:<fmt>` — output unembedding head
- `embed:<fmt>` — embedding table
- `l<N>:<fmt>` or `l<START>-<END>:<fmt>` — dense weights (`wproj` + `wo`) on layer `N` or inclusive range `START..END`
- `wproj<N>:<fmt>` / `wproj<START>-<END>:<fmt>` — input projection weights on specified layer(s)
- `wo<N>:<fmt>` / `wo<START>-<END>:<fmt>` — output projection weights on specified layer(s)

---

## 3. Speculative Decoding / Drafter Flags

Shared engine flags controlling speculative decoding. `--drafter` and `--spec` are mutually exclusive.

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--drafter {auto,none,dspark,dflash2,mtp,suffix,hybrid}` | `SEPPIA_DRAFTER` | `auto` | Speculative drafter backend (`auto`: GPU profile default + `DFlash2` auto-discovery) |
| `--spec` | — | `false` | Shorthand for `--drafter dspark` (mutually exclusive with `--drafter`) |
| `--drafter-path PATH` | `SEPPIA_DRAFTER_PATH` | `<MODEL>/dflash2` or `<MODEL>-DFlash2` | Path to external drafter weights (`DFlash2` / `DSpark`); fails fast if path does not exist or if combined with `--drafter none` |
| `--draft-tokens N`, `--drafter-tokens` *(advanced)* | `SEPPIA_DRAFT_TOKENS` | `7` | Maximum speculative draft tokens per round in `[1, 16]` (clamped per drafter: `<= 7` for `dspark`/`mtp`/`suffix`, `<= block_size - 1` for `dflash2`) |
| `--draft-shortlist PATH`, `--drafter-shortlist` *(advanced)* | `SEPPIA_DRAFT_SHORTLIST` | — | Custom `uint32` draft vocabulary shortlist binary for `DSpark` |
| `--draft-experts N`, `--drafter-experts` *(advanced)* | `SEPPIA_DRAFT_EXPERTS` | `0` (all) | Active expert subset for native drafter (`0` keeps all, or `[3, 128]`) |
| `--draft-profile PATH`, `--drafter-profile` *(advanced)* | `SEPPIA_DRAFT_PROFILE` | — | Expert ID profile list for `--draft-experts` pruning |
| `--min-confidence F`, `--drafter-min-confidence` *(advanced)* | `SEPPIA_MIN_CONFIDENCE` | `0.8` *(MTP default `0.65` unless explicit)* | Minimum draft token probability threshold in `[0, 1]` (`0` disables adaptive cutoff) |
| `--suffix-corpus PATH` | `SEPPIA_SUFFIX_CORPUS` | — | Tier-2 suffix corpus binary (`.bin`) built with `seppia suffix-build` (requires an active drafter; rejected with `--drafter none` or `--profile none`) |

---

## 4. KV Cache Parking & Tiering Flags

Shared engine flags for multi-tier prefix caching (pinned host RAM and NVMe disk spill).

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--kv-host-budget SIZE\|auto\|off` | `SEPPIA_KV_HOST_BUDGET` | `auto` | Pinned host-RAM KV prefix parking budget (`auto` sizes safely from available RAM; `off`/`none`/`0` disables; explicit unit suffix required, e.g. `4G`, `512M`) |
| `--kv-disk off\|auto\|DIR`, `--kv-disk-dir` | `SEPPIA_KV_DISK_DIR` | `off` *(`auto` in `warmup`)* | NVMe KV parking directory (`auto` uses `$SEPPIA_KV_DISK_DIR` or `~/.cache/seppia/kv`; `--kv-disk-dir` is an alias) |
| `--kv-disk-budget SIZE` | `SEPPIA_KV_DISK_BUDGET` | `16gb` *(when `--kv-disk` active)* | NVMe KV parking byte budget (`> 0`, explicit unit suffix required, e.g. `16G`; requires `--kv-disk` or `SEPPIA_KV_DISK_DIR`) |
| `--min-park-tokens N` *(advanced)* | `SEPPIA_MIN_PARK_TOKENS` | `256` | Minimum prompt token length eligible for KV parking (`>= 0`) |

---

## 5. Vision / Multimodal Flags

`--vision` is a shared engine flag; the image limit flags apply to `seppia serve`.

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--vision [auto\|on\|off\|resident\|dynamic]`, `--no-vision` | `SEPPIA_VISION` | Profile default | Vision tower mode (`resident` keeps weights in VRAM; `dynamic` streams on demand; bare `--vision` sets `on`; `--no-vision` aliases `off`; `--vision=PATH` inline form still sets weights path, while space-separated `--vision MODEL` never steals positional `MODEL`) |
| `--vision-path PATH`, `--mmproj PATH` | `SEPPIA_VISION_PATH` | Auto-discovered | Explicit `mmproj-*.gguf` sidecar or Safetensors vision directory (auto-enables vision; rejected with `--vision off`) |
| `--image-max-tokens N` *(serve, advanced)* | — | `4096` | Max tokens (`40x40` tiles) per single image (`1 <= N <= 4096`); larger images downscale to fit |
| `--max-image-tokens N` *(serve, advanced)* | — | `32768` | Max total image tokens across all images in a single request (`>= 0`) |
| `--max-images N` *(serve, advanced)* | — | `16` | Max images accepted per request (`>= 0`); extra images are omitted with a system note |

---

## 6. Adapters & Activation Editing Flags

All adapter and activation editing flags are advanced engine options (`--help-all`).

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--lora PATH[:SCALE]` *(advanced)* | — | — | GGUF or Safetensors/PEFT LoRA adapter folded into dense weights at load time (repeatable; default `SCALE` is `1.0`) |
| `--ablate PATH` *(advanced)* | `SEPPIA_ABLATE` | — | Orthogonal ablation Safetensors file path |
| `--steer PATH` *(advanced)* | `SEPPIA_STEER` | — | Activation steering vector path (`.safetensors` or `.gguf`) |
| `--steer-scale F` *(advanced)* | `SEPPIA_STEER_SCALE` | `1.0` | Scalar multiplier applied to steering vector alphas |
| `--control-vector PATH[:SCALE][,...]`, `--control-vector-scaled` *(advanced)* | `SEPPIA_CONTROL_VECTOR` | — | GGUF control vector(s) added per layer (repeatable and comma-separated; default `SCALE` is `1.0`; `--control-vector-scaled` is an alias). Passing `--control-vector` replaces any `SEPPIA_CONTROL_VECTOR` list |
| `--control-vector-layer-range START:END` *(advanced)* | `SEPPIA_CONTROL_VECTOR_LAYER_RANGE` | `1:n_layer-1` | Inclusive layer index range (`START <= END`) for control vectors |

---

## 7. Profiles & Warmup Presets

### GPU Serving Profiles (`--profile` / `SEPPIA_PROFILE`)

When `--profile auto` (the default) is active, `seppia` detects RTX 3090 (`sm_86`, 20–28 GiB, 78–86 SMs), RTX 4090 (`sm_89`, 20–28 GiB, 120–136 SMs), or RTX 5090 (`sm_120`, 28–36 GiB, 160–180 SMs). Other GPUs fall back to the `auto` VRAM tier (`>= 30 GiB` vs `< 30 GiB`). Any explicit `--quant`, `--ctx`, `--drafter`, `--embed-host`, `--vision`, or `--prefill-chunk` flag overrides the profile value.

| Profile | `dense` | `kv` | `ctx` | `prefill_chunk` | `drafter` | `embed_host` | `vision` | Notable Kernel Paths |
|---|---|---|---|---:|---|---|---|---|
| `3090` | `int8` | `k8v4` *(Inkling2)* / `int8` *(Qwen4)* | `auto` (`<= 512K`) | `2048` | `dspark` | `on` | `off` | `moe_down_nvfp4=split_k`, `moe_down_mxfp8=fused_persistent`, `prefill_gemm=heuristic`, `sliding_prefill=whole_chunk` |
| `4090` | `int8` | `k8v4` *(Inkling2)* / `int8` *(Qwen4)* | `auto` (`<= 512K`) | `2048` | `dspark` | `on` | `off` | `moe_down_nvfp4=split_k`, `moe_down_mxfp8=split_k`, `prefill_gemm=pinned_algo`, `sliding_prefill=split_1024_l2` |
| `5090` | `fp8` | `fp8` | `262144` | `4096` | `dspark` | `off` | `on` | `moe_down_*=fused_persistent`, `moe_mma=block_scaled_120a` (on `sm_120a`), `pdl=on`, `sliding_prefill=split_1024_l2` |
| `auto` (`>= 30 GiB`) | `fp8` *(or `bf16`)* | `fp8` *(or `int8`)* | `65536` | `2048` on `30–47 GiB` / `4096` on `>= 48 GiB` | `dspark` | `off` | `on` | Auto-selected from GPU `Facts` (`has_fp8`, `has_clusters`, `has_pdl`, `l2_bytes`) |
| `auto` (`< 30 GiB`) | `int8` | `k8v4` *(Inkling2)* / `int8` *(Qwen4)* | `auto` (`<= 512K`) | `2048` | `dspark` | `on` | `off` | Auto-selected from GPU `Facts` |
| `none` | `bf16` | `fp8` *(or `int8`)* | `65536` | `2048` | `none` | `off` | `on` | Unoptimized baseline (`gates_router=non_coop`, `l2_hints` if supported) |

> **Per-model KV support:** `k8v4`, `int4`, `fp4`, `tq4`, and `tq3` are Inkling-2-Mini only. Qwen4 rejects `--quant kv=k8v4` and supports `bf16`, `fp8`, `int8`, `seal4`, `seal42`, `seal3`, and `seal2` (defaulting to `int8` on `3090`/`4090` when `--quant kv=...` is not passed).

### Warmup Prefix Presets (`seppia warmup --preset`)

Built-in agent prompt prefixes for `seppia warmup` (mutually exclusive with `--messages`):

| Preset | What It Warms |
|---|---|
| `opencode` *(default)* | OpenCode system prompt + `build` agent tool schemas (probes variable env tail to find the exact invariant token prefix) |
| `opencode-build` | Identical to `opencode` (OpenCode system prompt + `build` agent tool schemas) |
| `opencode-plan` | OpenCode system prompt + `plan` agent tool schemas |
| `none` | Empty plan (no built-in prefix; requires `--messages FILE` to supply messages/tools) |

---

## 8. Sampling & Generation Flags (`seppia serve`)

Default sampling parameters for HTTP requests that omit them. Resolution order: built-in defaults (`temperature=1.0`, `top_p=1.0`, `top_k=off`, `min_p=0.0`, `presence_penalty=0.0`, `frequency_penalty=0.0`, `repeat_penalty=1.0`, `repeat_last_n=0`) → model defaults (`generation_config.json` for Safetensors or `general.sampling.*` metadata for GGUF) → CLI flags below → per-request API fields.

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--temperature F` | — | Model / `1.0` | Default sampling temperature in `[0, 2]` (`0` = greedy) |
| `--top-p F` | — | Model / `1.0` | Default nucleus sampling `top_p` in `(0, 1]` |
| `--top-k N` | — | Model / `0` (off) | Default `top_k` (`>= 0`; `0` disables) |
| `--min-p F` | — | Model / `0.0` | Default `min_p` threshold in `[0, 1]` (`0` disables) |
| `--presence-penalty F` | — | Model / `0.0` | Default `presence_penalty` in `[-2, 2]` |
| `--frequency-penalty F` | — | Model / `0.0` | Default `frequency_penalty` in `[-2, 2]` |
| `--repeat-penalty F` | — | Model / `1.0` | Default `repeat_penalty` (`> 0`; `1.0` disables) |
| `--repeat-last-n N` | — | Model / `0` | Default `repeat_last_n` (`-1` = prompt + generated, `0` = all generated tokens, `> 0` = last `N` tokens) |

---

## 9. Server (`seppia serve`) Flags

In addition to all [Engine](#2-engine--model-loading-flags), [Drafter](#3-speculative-decoding--drafter-flags), [KV Parking](#4-kv-cache-parking--tiering-flags), [Vision](#5-vision--multimodal-flags), [Editing](#6-adapters--activation-editing-flags), and [Sampling](#8-sampling--generation-flags-seppia-serve) flags:

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--host ADDR` | — | `127.0.0.1` | Bind address (mutually exclusive with `--listen`; non-loopback without `--api-key` logs a startup warning) |
| `--port PORT` | — | `8003` | TCP listen port (`0..65535`; mutually exclusive with `--listen`) |
| `--listen HOST:PORT` | `SEPPIA_LISTEN` | — | Combined `host:port` or `[ipv6]:port` listen address (mutually exclusive with `--host` and `--port`) |
| `--admin-host ADDR` | — | `127.0.0.1` | Bind address for isolated admin/HUD/metrics listener |
| `--admin-port PORT` | — | `0` (shared) | Isolated port for `/admin/*`, `/hud`, and `/metrics` routes (`0` shares main listener) |
| `--api-key KEY` | `SEPPIA_API_KEY` | *(no auth)* | Require `Authorization: Bearer KEY` or `x-api-key: KEY` on all `/v1/*` routes (mutually exclusive with `--api-key-file`; empty/newline keys rejected) |
| `--api-key-file PATH` | `SEPPIA_API_KEY` | *(no auth)* | Read API key from `PATH`, keeping it out of the process list (mutually exclusive with `--api-key`) |
| `--admin-api-key KEY` | `SEPPIA_ADMIN_API_KEY` | *(no auth)* | Require `X-Admin-Key: KEY` on `/admin/*` routes (mutually exclusive with `--admin-api-key-file`) |
| `--admin-api-key-file PATH` | `SEPPIA_ADMIN_API_KEY` | *(no auth)* | Read admin key from `PATH` (mutually exclusive with `--admin-api-key`) |
| `--unsafe-admin-no-auth` *(advanced)* | — | `false` | Explicitly allow non-loopback `--admin-host` with no admin key |
| `--model ID=PATH[:cards=0]` | — | — | Repeatable multi-model catalog entry (mutually exclusive with positional `MODEL`) |
| `--models-config JSON` | — | — | JSON catalog file describing multiple models (mutually exclusive with positional `MODEL`) |
| `--models-preset INI` | `SEPPIA_MODELS_PRESET` | — | Load models from an INI preset (see [Model presets](#model-presets)); mutually exclusive with positional `MODEL`, `--model`, and `--models-config` |
| `--max-loaded-models N` | — | `1` | Maximum simultaneously loaded models (`>= 1`) |
| `--model-cache SIZE\|off` | — | `off` | Linux VMM RAM parking budget for evicted models (explicit unit suffix required, e.g. `4G`, `512M`, or `off`/`0`) |
| `--queue-timeout-s S` | — | `60` | Max wait seconds for queued model swap (`> 0`) |
| `--drain-timeout-s S` | — | `30` | Graceful shutdown drain timeout in seconds (`>= 0`) |
| `--max-connections N` *(advanced)* | — | `1024` | Maximum concurrent TCP connections (`>= 1`) |
| `--cors-origin ORIGIN` | `SEPPIA_CORS_ORIGIN` | `*` | `Access-Control-Allow-Origin` header value (`off` disables CORS header) |
| `--model-id NAME` | — | Checkpoint name | Model ID reported by `/v1/models` and API responses |
| `--max-model-len N` *(advanced)* | — | Engine `--ctx` | Override context length reported/enforced by the API (`>= 0`; `0` uses engine context) |
| `--max-queue N` *(advanced)* | — | `64` | Maximum waiting requests queued behind the active generation job (`>= 0`) |
| `--zdr` | — | `false` | Zero data retention: disable request logging, KV disk cache, and cross-request cache reuse |
| `--stats-history N` | — | `240` | Rolling telemetry history samples in `[0, 4096]` |
| `--lora-dir DIR` | — | — | Jailed base directory for dynamic `/admin/lora/load` adapters |
| `--log-format {text,json}` | — | `text` | Stderr log format |
| `--lang LOCALE` | `SEPPIA_LANG` | `en` | UI/HUD locale: `auto`, `en`, `zh-CN`, `zh-TW`, `ja`, `ko`, `fr`, `de`, `es` |
| `--rpm-limit N` | — | `0` (off) | Global requests-per-minute cap (`>= 0`) |
| `--tpm-limit N` | — | `0` (off) | Global prompt tokens-per-minute cap (`>= 0`) |
| `--structured-outputs [on\|off]`, `--no-structured-outputs` | — | `on` | Enforce OpenAI `response_format` (`json_object` / `json_schema`) via vendored XGrammar (`on/off/1/0/true/false`; `off` returns HTTP `400`; bare flag sets `on`; `--no-structured-outputs` aliases `off`) |
| `--default-effort LEVEL` | — | *(model default)* | Default `reasoning_effort` applied when a request omits `reasoning_effort` (`none`/`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`); explicit per-request `reasoning_effort` or `enable_thinking: false` always takes precedence |
| `--thinking-max-tokens N` | — | `0` *(off)* | Hard cap on thinking tokens when a request omits `thinking_budget_tokens` (`>= 0`, `0` disables; takes `min(reserve_budget, N)` when `--thinking-answer-reserve` is also active) |
| `--thinking-answer-reserve N` | — | `512` (`0` = off) | Reserve at least `min(N, max(min(64, max_new_tokens/2), max_new_tokens/3))` tokens for the final answer when thinking is enabled and no explicit request thinking budget is set (`>= 0`, `0` disables) |
| `--thinking-loop-guard [off\|on\|N]`, `--no-thinking-loop-guard` | — | `on` (`32`) | Force-close thinking when a trailing `N`-gram repeats within the last 2048 thinking tokens (`off`/`false`/`0` disables; bare flag or `on`/`true` uses `32`; `N` in `[8, 128]`) |
| `--thinking-close-note TEXT` | — | `""` *(raw `</think>`)* | Transition text inserted (with `\n\n` prefix) before `</think>` when `--thinking-answer-reserve` or a thinking budget closes thinking (`""` forces raw `</think>` only) |
| `--thinking-loop-note TEXT` | — | `"I am repeating myself; let me stop thinking and give a direct answer now."` | Transition text inserted (with `\n\n` prefix) before `</think>` when `--thinking-loop-guard` closes thinking (`""` forces raw `</think>` only) |
| `--log-level LEVEL` | — | `INFO` | Server log verbosity: `TRACE`, `DEBUG`, `INFO`, `WARN` (`WARNING`), `ERROR`, `OFF` (case-insensitive) |
| `--hud` | — | `false` | Live terminal telemetry panel instead of per-request log lines (requires a TTY) |
| `--banner [on\|off]`, `--no-banner` *(advanced)* | `SEPPIA_BANNER` | `on` | Startup banner and load progress HUD (`--no-banner` aliases `--banner off`) |

### Model presets

`seppia serve --models-preset FILE` serves several models from one INI file. Section names are model ids, `[*]` holds shared options, and keys are long flag names without `--`.

```ini
; seppia serve --models-preset models.ini --port 8080
version = 1

; Shared defaults: every section inherits these unless it sets its own.
[*]
ctx = 32768
temperature = 0.7
top-p = 0.95
; Server-wide preset keys (only valid in [*]).
load-on-startup = coder
cache-isolation = tenant

; Qwen4: fixed long context, PLE n-gram table, embeddings in host RAM, 2-bit KV,
; native MTP drafter (family default).
[coder]
model = /models/Qwen4-35B-A3B-UD-IQ4_NL.gguf
ple = /models/Qwen4-35B-A3B.ngram.gguf
ctx = 131072
embed-host = on
quant = kv=seal2
temperature = 0.2
top-p = 0.5
repeat-penalty = 1.05

; Inkling-2-Mini exposed as "writer": context sized from free VRAM, k8v4 KV (Inkling only).
; Its default DSpark drafter (= spec) needs BF16 embeddings, which GGUF quants lack.
[inkling-2-mini]
model = /models/Inkling-2-Mini-UD-IQ4_XS.gguf
alias = writer
ctx = auto
drafter = none
quant = kv=k8v4
temperature = 1.1
top-k = 40
min-p = 0.05
presence-penalty = 0.3

; Same Qwen4 weights as a strict variant: GPU 0, short context, no drafter, greedy.
[qwen4-strict]
model = /models/Qwen4-35B-A3B-UD-IQ4_NL.gguf
cards = 0
ctx = 8192
drafter = none
max-model-len = 4096
temperature = 0.0
```

| Rule | Behavior |
| :--- | :--- |
| Precedence | Command line > model section > `[*]` |
| Keys | Any per-model engine flag. Plain aliases resolve to their flag (`ple` sets `--ple-path`); value aliases such as `no-<flag>` are rejected (write `<flag> = off`) |
| Sampling | `temperature`, `top-p`, `top-k`, `min-p`, penalties, and `max-model-len` apply per model and show in `/v1/models` as `sampling_defaults` |
| Section-only keys | `model` (required), `id`/`alias` (rename), `cards = N` (single GPU index; cannot be combined with `device` in one section) |
| `[*]`-only keys | `load-on-startup = ID`, `cache-isolation` (server-wide; `--cache-isolation` on the command line wins; `--zdr` forces `off`) |
| Lazy start | Without `load-on-startup` no model loads at startup and `/ready` reports ready; each model loads on its first request. `/ready` stays ready even if a model later fails to load: the load error is returned to the request that triggered it |
| Server-wide flags | `host`, `port`, `api-key`, `qcache`, ... are rejected in the file and set on the command line |
| Paths | Relative paths and `~` are used as written, relative to the current directory; `~` is not expanded |
| File syntax | Duplicate `[*]` or sections, `version` inside a section, and NUL bytes are rejected; UTF-8 BOM and CRLF are accepted |
| Not llama.cpp-compatible | Keys are seppia long flag names (no `c`/`ngl`/`hf`/short forms); `chat-template` is unsupported |

---

## 10. Subcommand-Specific Flags

### `seppia bench`

Accepts all [Engine](#2-engine--model-loading-flags) flags plus:

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--suite SUITE` | — | `v3` | Benchmark suite: `v3` / `all` (short + code + agent + long), `smoke`, or comma-separated subset of `short`, `code`, `agent`, `long` |
| `--bench-dir DIR` | `LLM_SERVING_BENCH_CACHE` | `~/.cache/llm-serving-bench` | Local cache directory for `llm-serving-bench` v3.3 JSONL files (auto-downloaded via `curl` if absent) |
| `--limit N` | — | `0` (all) | Cap prompts per category / agent sessions (`>= 0`; `0` runs all) |
| `--lengths LIST` | — | `4K,8K,16K,32K,224K,512K` | Comma-separated context lengths for the `long` suite (e.g. `4096,32768` or `4K,32K`) |
| `--repeat-long N` | — | `1` | Repetitions for long-context windows `> 32K` (`> 0`) |
| `--tokens N` | — | `512` *(smoke)* / dataset default | Maximum tokens generated per run (`> 0`; in `v3` suites overrides per-item `max_tokens` when explicitly passed) |
| `--runs N` | — | `3` | Repetitions per prompt / window `<= 32K` (`> 0`) |
| `--effort LEVEL` | — | Model default | Reasoning effort passed to the chat template |
| `--temperature F` | — | `0.0` | Sampling temperature in `[0, 2]` |
| `--concurrency LIST` | — | — | Comma-separated concurrency levels (e.g. `1,4,8,16`) |
| `--requests N` | — | `C` | Total requests per concurrency level (`>= 0`) |
| `--mixed-prefill` | — | `false` | Mix staggered long prefills during concurrent decode |
| `--par-test` | — | `false` | Verify concurrent greedy parity against `C=1` reference |
| `--json PATH` | — | — | Write machine-readable JSON benchmark report to `PATH` |

### `seppia ppl`

Accepts all [Engine](#2-engine--model-loading-flags) flags (drafter forced to `none`; vision defaults to `off` unless `--vision` is passed) plus:

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--corpus FILE`, `--file` | — | *(required)* | JSON corpus (`[{domain, text\|token_ids}]`) or plain text file (`--file` is an alias) |
| `--out PATH`, `--json` | — | — | Write per-domain and per-document JSON metrics to `PATH` (`--json` is an alias) |
| `--window N` | — | Model `--ctx` | Sliding-window context length (`>= 0`, clamped to `[2, max_ctx]`) |
| `--stride N` | — | `window / 2` | Sliding-window stride for sequences longer than `--window` (`>= 0`) |
| `--max-tokens N` | — | `0` (unlimited) | Cap total scored tokens across the corpus (`>= 0`) |
| `--prefill-eval S` | — | `0` (off) | Prefill-path NLL mode: prefill prefixes ending at `eval_start + i*S` (mutually exclusive with `--prefill-tail`) |
| `--prefill-tail N` | — | `0` (off) | Prefill-conditioned decode mode: prefill prefix then score last `N` tokens (mutually exclusive with `--prefill-eval`) |
| `--domains SUBSTR` | — | — | Comma-separated domain substring filter |
| `--add-bos` | — | `false` | Prepend model BOS token to text documents when missing |
| `--special` | — | `false` | Parse special/added tokens when encoding text documents |

### `seppia validate`

Accepts all [Engine](#2-engine--model-loading-flags) flags plus the options below. The six mode flags (`--record-logits`, `--compare-logits`, `--verify-path`, `--gen-tokens`, `--generate`, `--path`) are mutually exclusive; omitting all six runs golden manifest logit validation.

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--golden DIR` | — | `tests/golden/model` | Golden reference directory containing `manifest.json` |
| `--cases SUBSTR` | — | — | Comma-separated case name substring filter |
| `--prompts FILE` | — | — | JSON prompt suite for `--record-logits` or `--gen-tokens` |
| `--record-logits PATH` | — | — | Record full-vocab reference logits to `PATH` (requires `--prompts`) |
| `--compare-logits PATH` | — | — | Compare full-vocab logits against recorded reference at `PATH` |
| `--verify-path FILE` | — | — | Verify emitted `token_ids` in `FILE` against width-1 logits |
| `--decode-steps N` | — | `8` | Greedy decode steps per prompt for `--record-logits` (`>= 0`) |
| `--gen-tokens N` | — | `0` | Generate up to `N` tokens per prompt in `--prompts` (`> 0` when given) |
| `--effort LEVEL` | — | Model default | Reasoning effort for `--prompts` |
| `--temperature F` | — | `0.0` | Sampling temperature for `--gen-tokens` in `[0, 2]` |
| `--json PATH` | — | — | Write machine-readable JSON validation report to `PATH` |
| `--generate` | — | `false` | Compare full `Engine::generate()` greedy tokens against golden cases |
| `--path N` | — | `0` | Validate an `N`-token greedy path against width-1 logits (`> 0` when given) |
| `--tie-margin X` | — | `0.5` | Allowed logit gap on `--path` / `--verify-path` (`>= 0`) |
| `--max-gap-rate R` | — | *(unset)* | Allowed gaps per 10,000 tokens above `--tie-margin` (`>= 0`) |
| `--max-kl X` | — | `0.25` | Per-stage KL divergence limit (`>= 0`) |
| `--max-mean-kl X` | — | `0.01` | Mean KL divergence limit (`>= 0`) |
| `--min-top1 F` | — | `0.95` | Minimum top-1 token agreement in `[0, 1]` |

### `seppia warmup`

Accepts all [Engine](#2-engine--model-loading-flags) flags (`--kv-disk` defaults to `auto` and `--kv-disk off` is rejected; host-RAM parking is disabled during warmup so the prefix parks directly to NVMe) plus:

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--preset NAME` | — | `opencode` | Built-in agent prefix: `opencode`, `opencode-build`, `opencode-plan`, `none` (mutually exclusive with `--messages`; see [Section 7](#7-profiles--warmup-presets)) |
| `--messages FILE` | — | — | OpenAI request JSON (`{messages\|system, tools, reasoning_effort}`) to warm instead of a preset (mutually exclusive with `--preset`) |
| `--effort LEVEL` | — | Template default | `reasoning_effort` value the client will send |
| `--dry-run` | — | `false` | Render and count prefix tokens without loading the model on GPU |

### `seppia suffix-build`

Does not load the GPU or accept engine flags (reads tokenizer only).

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `MODEL` *(positional, required)* | — | — | Model directory or `.gguf` path (used to load the tokenizer) |
| `--out PATH`, `-o` *(required)* | — | — | Output Tier-2 suffix corpus binary path (`.bin`) |
| `--from SOURCE` | — | `auto` *(when no `--input`)* | Repeatable agent history source: `opencode`, `claude`, or `auto` (both) |
| `--since DURATION` | — | `90d` | Only include history newer than `DURATION` (e.g. `90d`, `12h`, `2w`) |
| `--input PATH` | — | — | Repeatable source file or directory to index (skips hidden, `build*`, `node_modules`, binary, and `> 4 MiB` files) |
| `--include-tools` | — | `true` | Include tool calls and their inputs (mutually exclusive with `--no-tools`) |
| `--no-tools` | — | `false` | Drop tool calls from indexed history (mutually exclusive with `--include-tools`) |
| `--include-thinking` | — | `false` | Include reasoning / thinking blocks from history |
| `--max-tokens N` | — | `16M` | Corpus token budget (supports suffixes like `16M`, `500k`) |
| `--stats` | — | `false` | Print per-source snippet counts, duplicates, secret redactions, and top tools |

### `seppia plan`

Accepts all [Engine](#2-engine--model-loading-flags) flags plus:

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--json` | — | `false` | Emit machine-readable JSON memory plan to stdout |

### `seppia doctor`

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `MODEL` *(positional, optional)* | — | — | Model directory or `.gguf` path to inspect for config, tokenizer, chat template, MTP, DFlash2, mmproj, and PLE sidecars |
| `--device N` | — | `0` | CUDA device index to probe (`>= 0`) |
| `--json` | — | `false` | Emit build metadata and GPU probe report as JSON |

---

## 11. Environment Variables (`SEPPIA_*`)

All CLI flags take precedence over environment variables. Engine environment variables are parsed once in `options_from_env()` before CLI overrides are applied; runtime/kernel tuning variables are read directly by their respective subsystems.

### Engine, Quantization & Kernel Path Overrides

| Env Var | CLI Equivalent | Default | Allowed Values / Description |
|---|---|---|---|
| `SEPPIA_MODEL` | `MODEL` | — | Model checkpoint directory, `.gguf` path, bare store name, or HuggingFace `org/repo` (takes priority over `SEPPIA_MODEL_PATH`) |
| `SEPPIA_MODEL_PATH` | `MODEL` | — | Fallback model checkpoint path/name if `SEPPIA_MODEL` is unset |
| `SEPPIA_MODELS` | — | `~/.seppia/models`, `~/.cache/seppia/models` | Primary local model store searched before HuggingFace cache (`$HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub`; set `off` to disable) |
| `SEPPIA_DEVICE` | `--device` | `0` | CUDA device index (`>= 0`) |
| `SEPPIA_PROFILE` | `--profile` | `auto` | GPU serving profile: `auto`, `3090`, `4090`, `5090`, `none` |
| `SEPPIA_QUANT` | `--quant` | Profile default | Compound comma-separated `COMP=FMT` quantization spec (`dense`, `exl3-dense`, `drafter`/`draft`, `kv`, `vision`; `_` normalizes to `-`) |
| `SEPPIA_DENSE` | `--quant dense=...` | Profile default | Dense weight format (`auto`, `native`, `bf16`, `mxfp8`, `fp8`, `int8`, `int4`, or GGUF/EXL3 storage format name) |
| `SEPPIA_EXL3_DENSE` | `--quant exl3-dense=...` | Profile default | EXL3 dense weight mode: `native`, `q8_0` |
| `SEPPIA_DRAFTER_QUANT`, `SEPPIA_DRAFT_QUANT` | `--quant drafter=...` | Profile default | Drafter dense weight format: `int4`, `int8`, `bf16` |
| `SEPPIA_KV` | `--quant kv=...` | Profile default | KV cache format: `bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3`, `seal4`, `seal42`, `seal3`, `seal2` |
| `SEPPIA_VISION_QUANT` | `--quant vision=...` | `auto` | Vision tower quantization: `auto`, `bf16`, `fp8`, `int8`, `int4`, `w4a8` |
| `SEPPIA_CTX` | `--ctx` | Profile default | Fixed token count (`>= 16`), `auto` (up to `512000`), or `auto:CAP` |
| `SEPPIA_PREFILL_CHUNK` | `--prefill-chunk` | Profile default | Prompt tokens per prefill chunk (`> 0`) |
| `SEPPIA_EMBED_HOST` | `--embed-host` | Profile default | `auto` or boolean; keep BF16 embedding table in pinned host RAM |
| `SEPPIA_VISION` | `--vision` | Profile default | `auto` or boolean; enable or disable vision tower |
| `SEPPIA_VISION_PATH` | `--vision PATH` | Auto-discovered | Path to `mmproj-*.gguf` sidecar or Safetensors vision directory |
| `SEPPIA_PLE_PATH` | `--ple-path` | Auto-discovered | External Qwen4 PLE n-gram table checkpoint path |
| `SEPPIA_PLE_IO` | `--ple-io` | `auto` | Qwen4 PLE n-gram table I/O mode (`auto`, `direct`, `mmap`, or `ram`) |
| `SEPPIA_PLE_CACHE` | `--ple-cache` | `auto` | Bounded host-RAM cache for `io=direct` PLE SSD streaming (`auto`, `off`/`none`/`0`, bare MiB integer, or size with unit) |
| `SEPPIA_VRAM_BUDGET` | `--vram-budget` | `auto` | VRAM cap (`auto`/`off`/`none`/`0` or size with unit in `(0, 1024gb]`, e.g. `12gb`) |
| `SEPPIA_VRAM_RESERVE` | `--vram-reserve` | Auto | VRAM safety floor override (`off`/`none`/`0` or size with explicit unit in `[0, 1024gb]`) |
| `SEPPIA_VRAM_RESERVE_MIB` | `--vram-reserve-mib` | Auto | Legacy MiB alias for `SEPPIA_VRAM_RESERVE` (bare integer = MiB, or explicit unit) |
| `SEPPIA_MOE_HOST_BUDGET` | `--moe-host-budget` | `auto` | MoE expert bytes in pinned host RAM (`auto`, `off`/`none`/`0`, or size with explicit unit) |
| `SEPPIA_MOE_HOST_MB` | `--moe-host-mb` | `auto` | Legacy MiB alias for `SEPPIA_MOE_HOST_BUDGET` (bare MiB integer, or size with unit) |
| `SEPPIA_SPILL_MODE` | `--spill-mode` | `auto` | Spilled-MoE execution mode (`auto`, `hybrid`, or `gpu`) |
| `SEPPIA_LM_HEAD_Q6` | `--lm-head-q6`, `--no-lm-head-q6` | `0` (off) | Boolean; quantize `lm_head` to `Q6_K` at load time to reclaim VRAM for MoE experts (`1` enables, `0` disables; strictly off by default) |
| `SEPPIA_LAYER_POLICY` | `--layer-policy` | — | Per-layer dense weight policy override (`target:format[,...]`) |
| `SEPPIA_QUANT_OVERRIDE_DIR` | `--quant-override-dir` | — | Directory containing GPTQ INT4 Safetensors overrides |
| `SEPPIA_ABLATE` | `--ablate` | — | Ablation Safetensors file path |
| `SEPPIA_STEER` | `--steer` | — | Steering vector path (`.safetensors` or `.gguf`) |
| `SEPPIA_STEER_SCALE` | `--steer-scale` | `1.0` | Scalar multiplier for steering alphas |
| `SEPPIA_CONTROL_VECTOR` | `--control-vector` | — | Comma-separated `PATH[:SCALE]` GGUF control vectors |
| `SEPPIA_CONTROL_VECTOR_LAYER_RANGE` | `--control-vector-layer-range` | `1:n_layer-1` | Inclusive `START:END` layer range for control vectors |
| `SEPPIA_KV_HOST_BUDGET` | `--kv-host-budget` | `auto` | Pinned host-RAM KV parking budget (`auto`, `off`/`none`/`0`, or `SIZE`) |
| `SEPPIA_KV_DISK_DIR` | `--kv-disk` | `off` | NVMe KV parking directory (`off`, `auto` → `~/.cache/seppia/kv`, or `DIR`) |
| `SEPPIA_KV_DISK_BUDGET` | `--kv-disk-budget` | `16gb` *(when disk enabled)* | NVMe KV parking byte budget (`SIZE`, `> 0`) |
| `SEPPIA_MIN_PARK_TOKENS` | `--min-park-tokens` | `256` | Minimum prompt tokens eligible for KV parking (`>= 0`) |
| `SEPPIA_CUDA_GRAPHS` | `--cuda-graphs` | `1` (on) | Boolean; enable (`1`) or disable (`0`) CUDA Graph capture/replay |
| `SEPPIA_KV_GROW` | `--kv-grow` | `1` (on) | Boolean; enable (`1`) or disable (`0`) elastic CUDA VMM KV cache growth |
| `SEPPIA_PROMPT_SKIP` | `--prompt-skip` | `1` (on) | Boolean; enable (`1`) or disable (`0`) prefill tail-only prompt skip |
| `SEPPIA_MULTI_SLOT_SPEC` | `--multi-slot-spec` | `1` (on) | Boolean; enable (`1`) or disable (`0`) multi-slot speculative decoding |
| `SEPPIA_MAX_BATCH` | `--max-batch` | `auto` | Maximum concurrent batch slots (`auto` or `1..64`) |
| `SEPPIA_CACHE_ISOLATION` | `--cache-isolation` | `global` | KV prefix cache isolation mode: `global`, `tenant`, or `off` |
| `SEPPIA_ITL_TARGET_MS` | `--itl-target-ms` | `0` (off) | Target inter-token latency in ms for chunked prefill (`>= 0`) |
| `SEPPIA_PRUNED_UNEMBED` | — | `1` (on) | Boolean; enable (`1`) or disable (`0`) exact Tensor Core pruned unembedding |
| `SEPPIA_L2_HINTS` | — | GPU default | Override L2 cache hint policy: `off` or `evict_first` (requires CUDA 13.4+ build/runtime, driver 12.4+, `sm_80+`) |
| `SEPPIA_PDL` | — | GPU default | Override Programmatic Dependent Launch: `off` or `on` (requires `sm_90+`) |
| `SEPPIA_MOE_MMA` | — | GPU default | Override MoE MMA kernel path: `bf16_dequant` or `block_scaled_120a` (requires `sm_120a`) |

### Speculative Decoding & Model-Runtime Tuning

| Env Var | CLI Equivalent | Default | Allowed Values / Description |
|---|---|---|---|
| `SEPPIA_DRAFTER` | `--drafter` | `auto` | Speculative drafter: `auto`, `none`, `dspark`, `dflash2`, `mtp`, `suffix`, `hybrid` |
| `SEPPIA_DRAFTER_PATH` | `--drafter-path` | Auto-discovered | External drafter checkpoint path |
| `SEPPIA_DRAFT_SHORTLIST` | `--draft-shortlist` | — | Custom `uint32` draft shortlist binary for `DSpark` |
| `SEPPIA_SUFFIX_CORPUS` | `--suffix-corpus` | — | Tier-2 suffix corpus `.bin` path (also inspected by `seppia doctor`) |
| `SEPPIA_MIN_CONFIDENCE` | `--min-confidence` | `0.8` | Minimum draft token probability threshold in `[0, 1]` |
| `SEPPIA_DRAFT_TOKENS` | `--draft-tokens` | `7` | Maximum speculative draft tokens per round in `[1, 16]` |
| `SEPPIA_DFLASH2_VOCAB` | — | `0` (auto) | Integer override for `DFlash2` draft unembedding vocabulary rows (clamped to `[selector_top_k, valid_vocab]`) |
| `SEPPIA_DFLASH2_HOST_CODEBOOKS` | — | `1` (on) | Boolean; place `DFlash2` selector codebooks in pinned host RAM via zero-copy UVA (`1` = host RAM with automatic VRAM fallback, `0` = VRAM) |
| `SEPPIA_MTP_TAU` | `--min-confidence` | `0.65` | Float fallback confidence cutoff for Qwen4 Native MTP when `--min-confidence` / `SEPPIA_MIN_CONFIDENCE` is not explicitly set |
| `SEPPIA_MTP_STEPS` | `--draft-tokens` | `6` *(when `tau > 0`)* / `2` | Integer fallback draft step count for Qwen4 Native MTP when `--draft-tokens` / `SEPPIA_DRAFT_TOKENS` is not explicitly set |
| `SEPPIA_MTP_VOCAB` | — | `0` (auto) | Integer override for Qwen4 MTP vocabulary shortlist size |
| `SEPPIA_MTP_SUFFIX` | — | `1` (on) | Integer (`0`/`1`); wrap `--drafter mtp` with suffix-hybrid drafting (`1` = enabled, `0` = pure MTP) |
| `SEPPIA_HYBRID_STOP_D1` | — | `1` (on) | Integer (`0`/`1`); enable depth-1 MTP confirmation before suffix override in Qwen4 hybrid MTP drafter |
| `SEPPIA_TREE_SPEC` | — | `0` (off) | Boolean; opt into tree-speculative drafting mode in `DSpark` |
| `SEPPIA_PLE_PREFAULT` | — | Auto *(RAM headroom)* | Boolean; force-enable (`1`) or disable (`0`) background mmap prefaulting of Qwen4's PLE n-gram table |
| `SEPPIA_PLE_PRETOUCH` | — | `1` (on) | Boolean; enable (`1`) or disable (`0`) asynchronous host page pretouching for mmap PLE lookups |
| `SEPPIA_VISION_RESIDENT` | — | `0` (off) | Boolean; force Qwen4 vision tower weights to stay VRAM-resident instead of streaming on demand |
| `SEPPIA_QCACHE_DIR` | `--qcache-dir` | `~/.cache/seppia/qcache` | Custom directory for on-disk quantized dense weight caches (`.qcache`) |
| `SEPPIA_QCACHE` | `--qcache` | `1` (on) | Boolean; enable (`1`) or disable (`0`) on-disk quantized dense weight cache (takes precedence over `SEPPIA_NO_QCACHE`) |
| `SEPPIA_NO_QCACHE` | `--no-qcache` | `0` (cache on) | Boolean; legacy inverse toggle disabling on-disk quantized dense weight cache (`1` disables) |

### Server, Host Memory & Pinning

| Env Var | CLI Equivalent | Default | Allowed Values / Description |
|---|---|---|---|
| `SEPPIA_LISTEN` | `--listen` | — | Combined `host:port` or `[ipv6]:port` listen address when `--listen`/`--host`/`--port` are omitted |
| `SEPPIA_API_KEY` | `--api-key`, `--api-key-file` | *(no auth)* | API key required on `/v1/*` routes when neither `--api-key` nor `--api-key-file` is passed |
| `SEPPIA_ADMIN_API_KEY` | `--admin-api-key`, `--admin-api-key-file` | *(no auth)* | Admin key required on `/admin/*` routes when neither `--admin-api-key` nor `--admin-api-key-file` is passed |
| `SEPPIA_CORS_ORIGIN` | `--cors-origin` | `*` | `Access-Control-Allow-Origin` header value (`off` disables CORS header) |
| `SEPPIA_LANG` | `--lang` | `en` | Default UI/HUD locale (`auto`, `en`, `zh-CN`, `zh-TW`, `ja`, `ko`, `fr`, `de`, `es`) |
| `SEPPIA_BANNER` | `--banner`, `--no-banner` | `1` (on) | Boolean; enable (`1`) or disable (`0`) startup banner and load progress HUD |
| `SEPPIA_HOST_RAM_MB` | — | `0` (auto-detect) | Override detected host RAM total in MiB (`int`, `> 0`) for budget calculations |
| `SEPPIA_HOST_PIN_LIMIT_MB` | — | Linux: `min(75% RAM, RAM - 4 GiB)`; Windows: `min(50% RAM, RAM - 4 GiB)` | Override maximum total CUDA pinned host RAM ceiling in MiB (`int`) |
| `SEPPIA_HOST_PIN_HEADROOM_MB` | — | Linux: `clamp(RAM/16, 1–2 GiB)`; Windows: `clamp(RAM/8, 2–4 GiB)` | Override free host RAM headroom reserved before pinning in MiB (`int`) |

### Other Standard Environment Variables

| Env Var | Used By | Purpose |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `serve` telemetry | Maps CUDA device indices to physical NVML GPUs in the telemetry HUD and `/v1/stats` |
| `LLM_SERVING_BENCH_CACHE` | `bench` | Default cache directory for `llm-serving-bench` v3.3 JSONL files when `--bench-dir` is omitted |
| `NO_COLOR` | `serve` UI | Disables ANSI colors in the startup banner and terminal output when non-empty |
| `XDG_DATA_HOME` | `suffix-build`, `doctor` | Base directory for locating local OpenCode history (`$XDG_DATA_HOME/opencode`) |
| `HOME` | All commands | Base directory for default caches (`~/.cache/seppia/...`) and Claude Code history (`~/.claude`) |
