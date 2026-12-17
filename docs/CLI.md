# Seppia CLI & Environment Variable Reference

Complete reference for all `seppia` subcommands, CLI flags, aliases, profiles, warmup presets, and `SEPPIA_*` environment variables.

> **Precedence:** CLI flags always override `SEPPIA_*` environment variables, which override GPU profile defaults.
> **Help output:** `seppia <command> --help` shows common flags; `seppia <command> --help-all` lists every flag including advanced options.
> **Parsing conventions:**
> - **Options** accept `--flag VALUE` or `--flag=VALUE`. Use `--` to end option parsing and treat remaining tokens as positional arguments.
> - **Byte sizes** (`SIZE`) accept decimal numbers with binary suffixes: `b`, `k`/`kb`/`kib` (`1024`), `m`/`mb`/`mib` (`1024^2`), `g`/`gb`/`gib` (`1024^3`), `t`/`tb`/`tib` (`1024^4`), case-insensitive (e.g. `512m`, `16gb`, `1.5gib`).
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

Shared by `serve`, `bench`, `ppl`, `validate`, and `warmup`. Flags marked *(advanced)* appear under `--help-all`.

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `MODEL` *(positional)* | `SEPPIA_MODEL`, `SEPPIA_MODEL_PATH` | — | Model checkpoint directory (Safetensors) or `.gguf` file (`SEPPIA_MODEL` takes priority over `SEPPIA_MODEL_PATH`) |
| `--device N` | `SEPPIA_DEVICE` | `0` | CUDA device index (`>= 0`) |
| `--profile {auto,3090,4090,5090,none}` *(advanced)* | `SEPPIA_PROFILE` | `auto` | GPU serving profile preset (see [Section 7](#7-profiles--warmup-presets)) |
| `--quant COMP=FMT[,...]` | `SEPPIA_DENSE`, `SEPPIA_DRAFT_QUANT`, `SEPPIA_KV`, `SEPPIA_VISION_QUANT` | Profile default | Repeatable quantization spec; components: `dense`, `exl3_dense`, `draft`, `kv`, `vision` (details below) |
| `--ctx N\|auto\|auto:CAP` | `SEPPIA_CTX` | Profile default | Fixed context tokens (`>= 16`), `auto` (fits free VRAM up to `512000`), or `auto:CAP` (auto-fit capped at `CAP`) |
| `--prefill-chunk N` *(advanced)* | `SEPPIA_PREFILL_CHUNK` | Profile default (`2048` / `3072` / `4096`) | Prompt tokens processed per prefill chunk (`> 0`) |
| `--vram-budget SIZE\|auto` | `SEPPIA_VRAM_BUDGET` | `auto` | Hard VRAM cap (`0 < SIZE <= 1024gb`, unit suffix required, e.g. `8gb`, `12gb`, `16gb`, `12288mb`), or `auto`/`off`/`none`/`0` for all free VRAM minus 512 MiB margin. Budgets `< 20 GiB` automatically default to `--embed-host on` and `kv=seal2` unless explicitly overridden. Excess MoE experts spill to pinned host RAM via the on-device LRU cache |
| `--moe-host-mb MiB\|SIZE\|auto\|off` *(advanced)* | `SEPPIA_MOE_HOST_MB` | `auto` | MoE expert bytes kept in pinned host RAM (`auto` fits `--vram-budget`, `off`/`none` disables, bare integer is MiB, or specify a unit like `6gb`) |
| `--embed-host [auto\|on\|off]`, `--no-embed-host` | `SEPPIA_EMBED_HOST` | Profile default | Keep BF16 embedding table in pinned host RAM (bare `--embed-host` sets `on`; `--no-embed-host` aliases `--embed-host off`) |
| `--ple-path PATH` *(advanced)* | `SEPPIA_PLE_PATH` | Auto-discovered | External Qwen4 Per-Layer Embedding (PLE) n-gram table checkpoint path |
| `--ple-io {auto,direct,mmap,ram}` *(advanced)* | `SEPPIA_PLE_IO` | `auto` | Qwen4 PLE n-gram table I/O mode (`auto` prefers pinned UVA RAM -> `mmap` -> `direct`; `direct` forces batched async `O_DIRECT` SSD streaming; `mmap` uses OS page cache; `ram` pins in host RAM via UVA) |
| `--ple-cache auto\|off\|SIZE` *(advanced)* | `SEPPIA_PLE_CACHE` | `auto` | Bounded direct-mapped host-RAM cache for `io=direct` SSD-streamed PLE tables (`auto` sizes up to `min(spare/4, 2 GiB, table/4)`, `off`/`none`/`0` disables, bare integer is MiB, or specify a unit like `512mb`/`1gb`) |
| `--layer-policy SPEC` *(advanced)* | `SEPPIA_LAYER_POLICY` | — | Per-layer dense weight precision override (syntax below) |
| `--quant-override-dir DIR` *(advanced)* | `SEPPIA_QUANT_OVERRIDE_DIR` | — | Directory containing GPTQ INT4 Safetensors per-layer overrides |
| `--kv-grow [on\|off]`, `--no-kv-grow` | `SEPPIA_KV_GROW` | `on` | Elastic CUDA VMM KV cache growth on demand (bare `--kv-grow` sets `on`; `--no-kv-grow` aliases `--kv-grow off`) |
| `--qcache-dir DIR` *(advanced)* | `SEPPIA_QCACHE_DIR` | `~/.cache/seppia/qcache` | Directory for the on-disk quantized dense weight cache (`.qcache`) |
| `--no-qcache` *(advanced)* | `SEPPIA_NO_QCACHE` | `false` | Disable the on-disk quantized dense weight cache |
| `--no-cuda-graphs` *(advanced)* | `SEPPIA_CUDA_GRAPHS` | Graphs `on` | Disable CUDA Graph capture and replay (runs eager kernel launches) |

### `--quant` Components & Allowed Formats

Pass one or more comma-separated `COMP=FMT` pairs (flag is repeatable):

| Component | Allowed Formats | Env Var Equivalent |
|---|---|---|
| `dense` | `bf16`, `fp8`, `int8`, `int4` *(parser also accepts GGUF/EXL3 storage names: `q4_0`, `q5_0`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, `iq4_nl`, `iq4_xs`, `mxfp4`, `exl3`)* | `SEPPIA_DENSE` |
| `exl3_dense` | `native`, `q8_0` | — |
| `draft` | `int4`, `int8`, `bf16` | `SEPPIA_DRAFT_QUANT` |
| `kv` | `bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3`, `seal4`, `seal42`, `seal3`, `seal2` | `SEPPIA_KV` |
| `vision` | `auto`, `bf16`, `fp8`, `int8`, `int4`, `w4a8` *(alias for `int4`)* | `SEPPIA_VISION_QUANT` |

*Native Hugging Face block-128 FP8 checkpoints (such as `Qwen/Qwen4-35B-A3B-FP8`) auto-detect native `fp8_block` MoE experts, FP8 UVA PLE tables, and `tiktoken.model` automatically; set `--quant dense=fp8` or `--quant dense=bf16` to select dense projection precision.*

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
| `--drafter-path PATH` | `SEPPIA_DRAFTER_PATH` | `<MODEL>/dflash2` or `<MODEL>-DFlash2` | Path to external drafter weights (`DFlash2` / `DSpark`) |
| `--draft-tokens N` *(advanced)* | `SEPPIA_DRAFT_TOKENS` | `7` | Maximum speculative draft tokens per round in `[1, 16]` (clamped per drafter: `<= 7` for `dspark`/`mtp`/`suffix`, `<= block_size - 1` for `dflash2`) |
| `--draft-shortlist PATH` *(advanced)* | `SEPPIA_DRAFT_SHORTLIST` | — | Custom `uint32` draft vocabulary shortlist binary for `DSpark` |
| `--min-confidence F` *(advanced)* | `SEPPIA_MIN_CONFIDENCE` | `0.8` *(MTP default `0.65` unless explicit)* | Minimum draft token probability threshold in `[0, 1]` (`0` disables adaptive cutoff) |
| `--suffix-corpus PATH` | `SEPPIA_SUFFIX_CORPUS` | — | Tier-2 suffix corpus binary (`.bin`) built with `seppia suffix-build` (requires an active drafter; rejected with `--drafter none` or `--profile none`) |

---

## 4. KV Cache Parking & Tiering Flags

Shared engine flags for multi-tier prefix caching (pinned host RAM and NVMe disk spill).

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--kv-host-budget SIZE\|auto\|off` | `SEPPIA_KV_HOST_BUDGET` | `auto` | Pinned host-RAM KV prefix parking budget (`auto` sizes safely from available RAM; `off`/`none`/`0` disables) |
| `--kv-disk off\|auto\|DIR`, `--kv-disk-dir` | `SEPPIA_KV_DISK_DIR` | `off` *(`auto` in `warmup`)* | NVMe KV parking directory (`auto` uses `$SEPPIA_KV_DISK_DIR` or `~/.cache/seppia/kv`; `--kv-disk-dir` is an alias) |
| `--kv-disk-budget SIZE` | `SEPPIA_KV_DISK_BUDGET` | `16gb` *(when `--kv-disk` active)* | NVMe KV parking byte budget (`> 0`; requires `--kv-disk` or `SEPPIA_KV_DISK_DIR`) |
| `--min-park-tokens N` *(advanced)* | `SEPPIA_MIN_PARK_TOKENS` | `256` | Minimum prompt token length eligible for KV parking (`>= 0`) |

---

## 5. Vision / Multimodal Flags

`--vision` is a shared engine flag; the image limit flags apply to `seppia serve`.

| Flag | Env Var | Default | Description |
|---|---|---|---|
| `--vision [auto\|on\|off\|PATH]`, `--no-vision`, `--vision-path`, `--mmproj` | `SEPPIA_VISION`, `SEPPIA_VISION_PATH` | Profile default | Enable/disable the vision tower or pass an `mmproj-*.gguf` sidecar / Safetensors directory (bare `--vision` sets `on`; `--no-vision` aliases `--vision off`; `--vision-path` and `--mmproj` alias `--vision`) |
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
| `3090` | `int8` | `k8v4` | `auto` (`<= 512K`) | `2048` | `dspark` | `on` | `off` | `moe_down_nvfp4=split_k`, `moe_down_mxfp8=fused_persistent`, `prefill_gemm=heuristic`, `sliding_prefill=whole_chunk` |
| `4090` | `int8` | `k8v4` | `auto` (`<= 512K`) | `2048` | `dspark` | `on` | `off` | `moe_down_nvfp4=split_k`, `moe_down_mxfp8=split_k`, `prefill_gemm=pinned_algo`, `sliding_prefill=split_1024_l2` |
| `5090` | `fp8` | `fp8` | `262144` | `3072` | `dspark` | `off` | `on` | `moe_down_*=fused_persistent`, `moe_mma=block_scaled_120a` (on `sm_120a`), `pdl=on`, `sliding_prefill=split_1024_l2` |
| `auto` (`>= 30 GiB`) | `fp8` *(or `bf16`)* | `fp8` *(or `int8`)* | `65536` | `2048` on `30–47 GiB` / `4096` on `>= 48 GiB` | `dspark` | `off` | `on` | Auto-selected from GPU `Facts` (`has_fp8`, `has_clusters`, `has_pdl`, `l2_bytes`) |
| `auto` (`< 30 GiB`) | `int8` | `k8v4` | `auto` (`<= 512K`) | `2048` | `dspark` | `on` | `off` | Auto-selected from GPU `Facts` |
| `none` | `bf16` | `fp8` *(or `int8`)* | `65536` | `2048` | `none` | `off` | `on` | Unoptimized baseline (`gates_router=non_coop`, `l2_hints` if supported) |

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
| `--host ADDR` | — | `127.0.0.1` | Bind address (non-loopback without `--api-key` logs a startup warning) |
| `--port PORT` | — | `8003` | TCP listen port (`0..65535`) |
| `--api-key KEY` | `SEPPIA_API_KEY` | *(no auth)* | Require `Authorization: Bearer KEY` or `x-api-key: KEY` on all `/v1/*` routes (mutually exclusive with `--api-key-file`; empty/newline keys rejected) |
| `--api-key-file PATH` | `SEPPIA_API_KEY` | *(no auth)* | Read API key from `PATH`, keeping it out of the process list (mutually exclusive with `--api-key`) |
| `--cors-origin ORIGIN` | — | `*` | `Access-Control-Allow-Origin` header value (`off` disables CORS header) |
| `--model-id NAME` | — | Checkpoint name | Model ID reported by `/v1/models` and API responses |
| `--max-model-len N` *(advanced)* | — | Engine `--ctx` | Override context length reported/enforced by the API (`>= 0`; `0` uses engine context) |
| `--max-queue N` *(advanced)* | — | `4` | Maximum waiting requests queued behind the active generation job (`>= 0`) |
| `--structured-outputs [on\|off]`, `--no-structured-outputs` | — | `on` | Enforce OpenAI `response_format` (`json_object` / `json_schema`) via vendored XGrammar (`off` returns HTTP `400`; bare flag sets `on`; `--no-structured-outputs` aliases `off`) |
| `--thinking-answer-reserve N` | — | `512` (`0` = off) | Reserve at least `min(N, max(min(64, max_new_tokens/2), max_new_tokens/3))` tokens for the final answer when thinking is enabled and no explicit request thinking budget is set (`>= 0`, `0` disables) |
| `--thinking-loop-guard [off\|on\|N]` | — | `on` (`32`) | Force-close thinking when a trailing `N`-gram repeats within the last 2048 thinking tokens (`off` or `0` disables; bare flag or `on` uses `32`; `N` in `[8, 128]`) |
| `--thinking-close-note TEXT` | — | `"I have thought enough; I will act now."` | Transition text inserted (with `\n\n` prefix) before `</think>` when `--thinking-answer-reserve` or a thinking budget closes thinking (`""` forces raw `</think>` only) |
| `--thinking-loop-note TEXT` | — | `"I am repeating myself; let me stop thinking and give a direct answer now."` | Transition text inserted (with `\n\n` prefix) before `</think>` when `--thinking-loop-guard` closes thinking (`""` forces raw `</think>` only) |
| `--log-level LEVEL` | — | `INFO` | Server log verbosity: `TRACE`, `DEBUG`, `INFO`, `WARN` (`WARNING`), `ERROR`, `OFF` (case-insensitive) |
| `--hud` | — | `false` | Live terminal telemetry panel instead of per-request log lines (requires a TTY) |
| `--no-banner` *(advanced)* | — | `false` | Suppress the startup banner and load progress HUD |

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
| `SEPPIA_MODEL` | `MODEL` | — | Model checkpoint directory or `.gguf` path (takes priority over `SEPPIA_MODEL_PATH`) |
| `SEPPIA_MODEL_PATH` | `MODEL` | — | Fallback model checkpoint directory or `.gguf` path if `SEPPIA_MODEL` is unset |
| `SEPPIA_DEVICE` | `--device` | `0` | CUDA device index (`>= 0`) |
| `SEPPIA_PROFILE` | `--profile` | `auto` | GPU serving profile: `auto`, `3090`, `4090`, `5090`, `none` |
| `SEPPIA_DENSE` | `--quant dense=...` | Profile default | Dense weight format (`bf16`, `fp8`, `int8`, `int4`, or GGUF/EXL3 storage format name) |
| `SEPPIA_DRAFT_QUANT` | `--quant draft=...` | Profile default | Drafter dense weight format: `int4`, `int8`, `bf16` |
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
| `SEPPIA_MOE_HOST_MB` | `--moe-host-mb` | `auto` | MoE expert bytes in pinned host RAM (`auto`, `off`/`none`, bare MiB integer, or size with unit) |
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
| `SEPPIA_CUDA_GRAPHS` | `--no-cuda-graphs` | `1` (on) | Boolean; enable (`1`) or disable (`0`) CUDA Graph capture/replay |
| `SEPPIA_KV_GROW` | `--kv-grow` | `1` (on) | Boolean; enable (`1`) or disable (`0`) elastic CUDA VMM KV cache growth |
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
| `SEPPIA_NO_QCACHE` | `--no-qcache` | `0` (cache on) | Boolean; disable on-disk quantized dense weight cache (`1` disables) |

### Server, Host Memory & Pinning

| Env Var | CLI Equivalent | Default | Allowed Values / Description |
|---|---|---|---|
| `SEPPIA_API_KEY` | `--api-key`, `--api-key-file` | *(no auth)* | API key required on `/v1/*` routes when neither `--api-key` nor `--api-key-file` is passed |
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
