## Форк Bezooom: Qwen4-35B-A3B на 2×RTX 3090 и RTX 3060 12 ГБ

Ветка [`qwen4-seppia-393k`](https://github.com/Bezooom/seppia/tree/qwen4-seppia-393k) (база upstream `9d62907`) добавляет в Seppia профиль Qwen4-35B-A3B UD-IQ4_XS для 393K контекста на одной 24 ГБ карте и для 12 ГБ карты с 64 ГБ RAM, а также:

- раздельную температуру reasoning/answer: API-пара `thinking_temperature` / `answer_temperature`, CLI-дефолты `--thinking-temperature` / `--answer-temperature` и переменные лаунчера `THINKING_TEMPERATURE` / `ANSWER_TEMPERATURE`; по умолчанию `0.9` / `0.6`;
- expert-LoRA для Qwen4 `ffn_down_exps` (62 dense-адаптера и 31 expert-адаптер в `Qwen4-35B-A3B-Heretic-LoRA.gguf`), с исправлением индексации адаптеров в spill/cache-пути;
- быстрый профиль 393K с DFlash2 int8, `--embed-host on` и `--quant kv=seal2`;
- профиль `--3060`: 32K, `--vram-budget 10gb`, `--ple-io ram` на 64 ГБ RAM;
- portable bundle с лаунчерами `start_qwen4.sh` и `bench/` (Seppia-1200, 1200 заданий).

Замеры на 393216 контексте, 1×RTX 3090, split 0.9/0.6: без LoRA 340.9 ток/с (1022/1200 raw, 1152/1200 после нормализации, 20 диалогов вручную); с Heretic-LoRA 315.8 ток/с (802/1200 raw, 1147/1200 normalized).

Документация форка: [docs/QWEN4_FORK_393K.md](docs/QWEN4_FORK_393K.md). Код патча и профили лежат в ветке [`qwen4-seppia-393k`](https://github.com/Bezooom/seppia/tree/qwen4-seppia-393k); `.patch` экспортирован в `/run/media/bezoom/Ventoy/seppia-qwen4/patches/qwen4-seppia-393k.patch` на флешке.

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/seppia-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/seppia-banner-light.png">
    <img alt="sfumato seppia: bare-metal C++20 and CUDA LLM inference engine" src="docs/assets/seppia-banner-dark.png" width="100%">
  </picture>
</p>

<h3 align="center">
One of the fastest LLM inference engines in the world — bare-metal C++20 &amp; CUDA, zero runtime dependencies.
</h3>

<p align="center">
| <a href="#benchmarks"><b>Benchmarks</b></a> | <a href="#seppia-serve"><b>Serve &amp; UI</b></a> | <a href="#concurrency"><b>Concurrency</b></a> | <a href="#kv-cache-quantization--l1l2l3-tiering"><b>KV Cache</b></a> | <a href="#quickstart"><b>Quickstart</b></a> | <a href="#build"><b>Build</b></a> | <a href="docs/CLI.md"><b>CLI</b></a> | <a href="#license"><b>License</b></a> |
</p>

<p align="center">
  <b>Anthropic banned us for building this, so we use Gemini Neon.</b><br><br>
  <img alt="Anthropic account ban email" src="docs/assets/anthropic-ban.jpeg" width="300">
</p>

`seppia` is a single-binary C++20/CUDA engine for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (ModelOpt NVFP4, Official FP8, GGUF, Safetensors, EXL3) and [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) — no Python, no PyTorch, no external runtime stack. Prebuilt Linux and Windows releases ship for RTX 3090 (`sm_86`), RTX 4090 (`sm_89`), and Blackwell (`sm_120`/`sm_120a`), verified at `0` register spills and `0.00 MiB` VRAM leak. Sibling project: [sfumato-ai/tela](https://github.com/sfumato-ai/tela).

> [!IMPORTANT]
> **Commercial & Enterprise Licensing (`BUSL-1.1`):** Free for personal, academic, evaluation, and commercial use under **$1M** revenue/funding. Running at **>= $1M** or offering a **hosted API**? **[Book a 15-min call](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license)** · **[enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com)** · [ENTERPRISE.md](ENTERPRISE.md)

<p align="center">
  <img alt="seppia streaming Qwen4-35B-A3B UD-IQ4_XS at 804.2 tok/s in 1x real-time on one RTX 4090" src="docs/assets/seppia-demo-qwen4-1m-804tps-41ms.gif" width="100%">
  <br><sub>1x real-time on one 24 GiB RTX 4090: Qwen4-35B-A3B UD-IQ4_XS + DFlash2 + W4A8 Vision in 20.6 GiB VRAM — 804.2 tok/s, 41 ms TTFT (<a href="docs/assets/seppia-demo-qwen4-1m-804tps-41ms.mp4">MP4</a>).</sub>
</p>

---

## Benchmarks

All `v0.8.0` runs use CUDA Graphs + Mega-Graph on, `0` register spills across `sm_86`/`sm_89`/`sm_120a` (`cu128` & `cu134`), `0.00 MiB` VRAM leak, `temperature=0.0`, and [`Francesco/llm-serving-bench`](https://huggingface.co/datasets/Francesco/llm-serving-bench) `v3.3` ([`benchmark/bench.py`](benchmark/bench.py), full JSONs in [`benchmark/metrics.json`](benchmark/metrics.json)). All throughput numbers are **tok/s**.

### Qwen4-35B-A3B — RTX 4090 (`sm_89`, 24 GiB, `UD-IQ4_XS`)

<p align="center">
  <img src="docs/assets/fig_qwen4_4090_competitors.png" alt="Qwen4-35B-A3B RTX 4090 Decode and Cold Prefill Benchmark (seppia v0.8.0)" width="100%">
</p>

| Mode | KV | Ctx | All Short+Code | Math | Code (HE) | Agent | 16K Prefill | 224K Prefill | 224K Decode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Hybrid DFlash2+Suffix`** | `int8` | 262K | **579.4** | 793.3 | **1,108.4** | 443.8 | 19,342 | 17,231 | 461.6 |
| **`Hybrid DFlash2+Suffix`** | `seal2` | 512K | 564.0 | **835.0** | 904.8 | **483.3** | 18,817 | 16,025 | **470.5** |
| **Native `MTP`** | `int8` | 262K | 468.6 | 559.7 | 823.4 | 411.8 | 19,538 | 17,360 | 416.1 |
| **Plain** | `int8` | 262K | 253.7 | 256.5 | 257.1 | 240.4 | **19,723** | **17,752** | 229.2 |
| `Strata 0.1.75.1` `MTP` | `int8` | 262K | 313.6 | 331.0 | 429.1 | 285.0 | 8,850 | 8,448 | 233.4 |

### Qwen4-35B-A3B — RTX 3090 (`sm_86`, 24 GiB, 350 W, `UD-IQ4_XS`)

<p align="center">
  <img src="docs/assets/fig_qwen4_3090_competitors.png" alt="Qwen4-35B-A3B RTX 3090 Decode and Cold Prefill Benchmark (seppia v0.8.0)" width="100%">
</p>

| Mode | KV | Ctx | All Short+Code | Math | Code (HE) | Agent | 16K Prefill | 224K Prefill | 224K Decode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Hybrid DFlash2+Suffix`** | `int8` | 262K | **455.5** | **659.8** | **790.5** | **350.2** | **9,395** | **8,080** | **386.0** |
| **`Hybrid DFlash2+Suffix`** | `seal2` | 512K | 436.0 | 639.5 | 719.8 | 347.8 | 8,904 | 7,362 | 329.4 |
| **Native `MTP`** | `int8` | 262K | 361.9 | 418.5 | 635.0 | 317.0 | 8,984 | 7,789 | 273.0 |
| **Plain** | `int8` | 262K | 207.1 | 209.1 | 209.5 | 198.4 | 9,132 | 7,879 | 189.0 |
| `Strata 0.1.76` `MTP` | `int8` | 262K | 231.0 | 239.4 | 302.8 | 221.6 | 4,985 | 4,274 | 182.3 |
| `llama.cpp b12977` Plain | `q8_0` | 262K | 101.8 | 114.7 | 88.2 | 76.1 | 3,290 | 2,716 | 36.4 |

### Qwen4-35B-A3B — RTX PRO 6000 Blackwell (`sm_120a`, 96 GiB)

| Checkpoint | Dense | KV | 8K Prefill | 32K Prefill | 64K Prefill | 131K Prefill | 131K Warm TTFT |
|---|---|---|---:|---:|---:|---:|---:|
| **`NVFP4`** | **`mxfp8`** | `fp8` | **39,116** | **38,745** | **37,946** | **36,242** | 30.4 ms |
| **`NVFP4`** | `fp8` | `fp8` | 37,934 | 37,711 | 36,771 | 35,237 | **29.9 ms** |
| Official `FP8` | **`mxfp8`** | `fp8` | 37,583 | 36,649 | 35,551 | 34,047 | 38.5 ms |
| Official `FP8` | `fp8` | `fp8` | 36,517 | 35,580 | 34,564 | 33,151 | 35.6 ms |

*`--quant dense=mxfp8` uses native `sm_120` cuBLASLt `VEC32_UE8M0` block-scaled FP8 prefill (`+3%` faster, `5.6x` lower KL vs BF16) while keeping `lm_head` in `fp8`.*

### 12 GiB & 16 GiB GPUs (On-Device Expert LRU Cache)

<p align="center">
  <img src="docs/assets/fig_vram_lru_scaling.png" alt="seppia GPU Per-Expert LRU Cache scaling across 12 GiB, 16 GiB, and 24 GiB VRAM" width="100%">
</p>

Pass `--vram-budget auto` (`kv=seal2`, `--ctx 131072`) to spill excess MoE experts to pinned host RAM via the in-graph GPU LRU cache ([`src/kernels/moe/cache.cu`](src/kernels/moe/cache.cu)): **16 GiB** hits **`470.9 tok/s`** (`95–98%` hit rate, `15.2 GiB` peak), **12 GiB** hits **`280.9 tok/s`** (`83–91%` hit rate, `11.2 GiB` peak) on RTX 3090 with bit-exact logits.

> **Host RAM floor:** The GPU expert LRU cache + PLE table pin ~16 GiB of host RAM (`32+ GiB` system RAM recommended on Linux, `48–64 GiB` on Windows due to stricter WDDM pin limits). On tighter hosts, cap pinned memory with `SEPPIA_HOST_PIN_LIMIT_MB` to avoid unexpected zero-copy PCIe fallback.

### Inkling-2-Mini (`NVFP4 + MXFP8`, `kv=seal2`, `dense=int8`, `ctx=262K`)

| GPU | Plain Short | `DSpark` Short | `DFlash2` Short | `DFlash2` Code | `DFlash2` Math | 4K Prefill |
|---|---:|---:|---:|---:|---:|---:|
| **RTX PRO 6000** | 283.6 | 402.4 | **472.6** | **496.6** | **597.9** | 19,906 |
| **RTX 4090** | 207.9 | 290.3 | **337.3** | **368.8** | **436.5** | 14,202 |
| **RTX 3090** | 156.2 | 223.3 | **246.0** | **265.2** | **314.7** | 6,460 |

---

## `seppia serve`

One command serves OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages` for Claude Code), Prometheus `/metrics`, `/admin`, and an offline built-in Chat UI with live GPU/tok/s telemetry at `http://127.0.0.1:8003`:

<p align="center">
  <img src="docs/assets/seppia-chat-ui.png" alt="seppia serve built-in Chat UI streaming Qwen4-35B-A3B at 437.9 tok/s with live RTX 4090 HUD" width="100%">
</p>

- **Structured Outputs (`on` by default):** Vendored [XGrammar](https://github.com/mlc-ai/xgrammar) + zero-spill GPU logit bitmask enforces `json_object` and `json_schema` without breaking `<think>` or speculative verification (`--structured-outputs off` disables).
- **Thinking Guardrails:** `--thinking-answer-reserve 512` and `--thinking-loop-guard on` prevent empty answers and reasoning loops with zero fast-path overhead until the exact budget horizon.
- **API Auth & ZDR:** `--api-key` / `--api-key-file` / `SEPPIA_API_KEY` (constant-time check on `/v1/*`, OpenAI `Bearer` & Anthropic `x-api-key`), plus `--zdr` for zero-retention serving.
- **Ops CLI:** `seppia doctor [--json]`, `seppia warmup --preset opencode --kv-disk auto`, and `seppia suffix-build` (see [docs/CLI.md](docs/CLI.md)).

---

## Concurrency

`seppia serve` runs continuous batching (`--max-batch auto|1..64`), multi-slot speculative decoding, CUDA-graphed batched decode, and prefix-cache slot sharing. Measured aggregate throughput on **1× RTX PRO 6000 Blackwell** (`DFlash2`, `kv=int8`):

| Checkpoint | `C=1` | `C=4` | `C=8` | `C=64` |
|---|---:|---:|---:|---:|
| **`Qwen4-35B-A3B NVFP4`** | **531.8 tok/s** | **1,056.8 tok/s** | **1,395.5 tok/s** | **2,911.8 tok/s** |
| **Official `FP8`** | 494.7 tok/s | — | 1,128.2 tok/s | 2,428.0 tok/s |

*Control cache isolation per tenant with `--cache-isolation {global,tenant,off}` and chunked-prefill latency budgets with `--itl-target-ms N`.*

---

## KV Cache: Quantization & L1/L2/L3 Tiering

### All KV Formats (`--quant kv=<fmt>`)

Elastic CUDA VMM (`--kv-grow`, on by default) maps only active context pages physically at boot. Qwen4's 20.5B PLE n-gram table streams from host RAM at `0.00 GiB` VRAM (`--ple-io {auto,ram,mmap,direct}`).

| Format | Bits / Val | KV @ 1M (Inkling2) | 4K Mean KL ↓ | Top-1 Match ↑ | Spec Violations | Best For |
|---|---:|---:|---:|---:|---:|---|
| `bf16` | 16.00 | 32.00 GiB | `0.000000` | `100.00%` | 0 | Exact reference |
| `fp8` | 8.00 | 16.00 GiB | `0.003400` | `94.12%` | — | Blackwell / Ada FP8-TC prefill (scaled FP8 on Qwen4) |
| `int8` | 8.13 | 16.25 GiB | `0.006289` | `97.06%` | — | RTX 3090 / 4090 high-precision default |
| `k8v4` | 6.06 | 12.13 GiB | `0.003474` | `94.12%` | — | Balanced 24 GiB mixed precision (Inkling-2-Mini only; Qwen4 uses `int8`/`fp8`/`seal*`) |
| `tq4` | 4.06 | 8.13 GiB | `0.002057` | `97.06%` | 1 | TurboQuant 4-bit |
| `tq3` | 3.06 | 6.13 GiB | `0.011500` | `97.06%` | 2 | TurboQuant 3-bit |
| `seal4` | 4.41 | 8.82 GiB | `0.001062` | `100.00%` | 0 | Lossless-grade 4-bit [SealKV](docs/sealkv.md) |
| `seal42` | 3.41 | 6.82 GiB | `0.003492` | `100.00%` | 0 | Mixed 4-bit K / 2-bit V [SealKV](docs/sealkv.md) |
| `seal3` | 3.41 | 6.82 GiB | `0.002047` | `97.06%` | 0 | High-density 1M context |
| **`seal2`** | **2.41** | **4.82 GiB** | `0.004645` | `97.06%` | **0** | Max context (`512K–1M+` on 24 GiB, `12/16 GiB` cards) |

*4K logit fidelity measured via `seppia validate` against `kv=bf16` on RTX 4090 (`Inkling-2-Mini`, `dense=int8`); also supports `int4` (`4.06` b/v) and `fp4` (`4.50` b/v). Per-model support: Qwen4 (`bf16, fp8, int8, seal4, seal42, seal3, seal2`), Inkling-2-Mini (all 12). Full scaling curves in [docs/sealkv.md](docs/sealkv.md).*

### L1 / L2 / L3 Multi-Tier Prefix Caching

`seppia` automatically tiers shared conversation and agent prefixes (both paged full-attention KV blocks and GDN recurrent checkpoints) across three layers:

| Tier | Backing Store | Flag / Budget | Behavior |
|---|---|---|---|
| **L1 — GPU VRAM** | Paged KV pool (`--kv-grow`) | Active `--ctx` | Instant prefix reuse (`~30–39 ms` warm TTFT at 131K–242K) |
| **L2 — Pinned Host RAM** | Pinned host LRU slab | `--kv-host-budget auto\|SIZE\|off` | Async DMA park/restore across sessions & multi-turn chats |
| **L3 — NVMe Disk** | Fingerprinted on-disk store | `--kv-disk auto\|DIR`, `--kv-disk-budget 16G` | Persists across restarts; pre-warm with `seppia warmup --preset opencode --kv-disk auto` |

---

## Quickstart

```bash
# Install prebuilt binary (auto-detects cu134 / cu128 for sm_86 / sm_89 / sm_120)
curl -fsSL https://raw.githubusercontent.com/sfumato-ai/seppia/main/install.sh | sh
# Windows PowerShell: irm https://raw.githubusercontent.com/sfumato-ai/seppia/main/install.ps1 | iex
```

`MODEL` resolves local paths, `$SEPPIA_MODELS/<name>` (`~/.seppia/models`, `~/.cache/seppia/models`), or HuggingFace cache IDs (`org/repo`, `org/repo@rev`):

```bash
# RTX 5090 / RTX PRO 6000 (NVFP4 + Hybrid DFlash2+Suffix + Scaled FP8 KV)
hf download nvidia/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./DFlash2
seppia serve nvidia/Qwen4-35B-A3B-NVFP4 \
  --drafter hybrid --drafter-path ./DFlash2 --quant dense=fp8,kv=fp8 --ctx 140000 --port 8003

# RTX 3090 / RTX 4090 (24 GiB GGUF UD-IQ4_XS + Hybrid DFlash2+Suffix)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./UD-IQ4_XS
seppia serve ./UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter hybrid --drafter-path ./DFlash2 --quant kv=int8 --embed-host --port 8003

# Inkling-2-Mini (Hybrid DSpark + SealKV 2-bit)
hf download thinkingmachines/Inkling-2-Mini
seppia serve thinkingmachines/Inkling-2-Mini --drafter hybrid --quant kv=seal2,dense=int8,vision=int8 --port 8003
```

---

## Build

Requires CMake 3.28+, Ninja, C++20 compiler, and CUDA Toolkit 12.4+ (`sm_120a`: CUDA 12.8+, L2 hints: CUDA 13.4+):

```bash
git clone https://github.com/sfumato-ai/seppia.git && cd seppia
cmake --preset sm89 && cmake --build --preset sm89 -j   # presets: sm86 (3090), sm89 (4090), sm120 (5090/PRO 6000), dev (all)
cmake --workflow --preset cpu-tests                     # zero-GPU unit & serve tests
```

Docs: [CLI Reference](docs/CLI.md) · [Design](DESIGN.md) · [Modules](docs/MODULES.md) · [Batched Decode](docs/specs/batched_decode.md) · [SealKV](docs/sealkv.md) · [Perf Engineering](docs/PERF_ENGINEERING.md) · [Coding Style](docs/CODING_STYLE.md)

<details>
<summary><strong>References &amp; Credits</strong></summary>

- **Models & Drafters:** [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) · [tela](https://github.com/sfumato-ai/tela)
- **Kernels & Systems:** [SealKV](https://arxiv.org/abs/2612.02036) · [TurboQuant](https://arxiv.org/abs/2504.19874) · [FlashAttention-2/3](https://arxiv.org/abs/2407.08608) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [Hyper-Connections](https://arxiv.org/abs/2409.19606) · [DFlash](https://arxiv.org/abs/2602.06036) · [SuffixDecoding](https://arxiv.org/abs/2411.04975) · [CUTLASS](https://github.com/NVIDIA/cutlass) · [Marlin](https://arxiv.org/abs/2408.11743) · [XGrammar](https://github.com/mlc-ai/xgrammar) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [Strata](https://github.com/Niko1221/Strata) · [vLLM](https://github.com/vllm-project/vllm) · [SGLang](https://github.com/sgl-project/sglang)
- **Vendored C/C++:** `stb_image`, `cpp-httplib`, `nlohmann/json`, `spdlog`, `utf8proc`, `libwebp`, `XGrammar` (see [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt))

</details>

---

## License

Licensed by **ScrapeGraphAI Inc. (Sfumato AI)** under **[BUSL-1.1](LICENSE)** (converts to Apache-2.0 after 4 years). Free for personal, academic, evaluation, and commercial use under **$1M** total finances (60-day grace period). Commercial licenses for `>= $1M` production or hosted APIs: [enterprise@scrapegraphai.com](mailto:enterprise@scrapegraphai.com) · [Book a call](https://calendly.com/lorenzo-padoan-scrapegraphai/sfumato-ai-license) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CLA.md](CLA.md).
