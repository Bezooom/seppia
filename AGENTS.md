# `seppia` Agent Instructions

> **External contributor or coding agent?** Start with **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Read First

Before editing `src/`, `include/`, or `tests/`, follow the core engineering guides plus [DESIGN.md](DESIGN.md):
- [docs/CODING_STYLE.md](docs/CODING_STYLE.md): single source of truth for C++20/CUDA architecture, Code Judo, layer boundaries, `nn::Ctx` single-source scratch sizing, Rewrite Never Wrap, RAII GPU resources, Windows MSVC `/W4` + CUDA 12.8 rules, and zero prose comments.
- [docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md): runtime `[seppia:perf]` telemetry, static `perf_lint.py` CI rules, `nsys`, `ncu`, `check_spills.py`, `check_cuda_sanitizers.py`, and `profile_mem.py`.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): layer architecture, adding a new LLM family under `src/models/<family>/`, and `CMakePresets.json` build/test/spill commands.
- [docs/MODULES.md](docs/MODULES.md) & [docs/CLI.md](docs/CLI.md): module map, public seams, test inventory, and complete CLI flag reference.

## House Personas

| Agent | Use When |
| :--- | :--- |
| **[FUCKING_BIG_DICK_BUILDER](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md)** | Default C++20/CUDA first-try implementation standard. |
| **[BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** | Pre-PR / pre-merge structural & hygiene audit (`>= 250` lines, `>= 5` files, or arch/API change). |
| **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** | PR gatekeeper, fail-closed path router, and scorer (`0–10`). |
| **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** | Any `.cu`/`.cuh` kernel edit: Cold-L2 Graph `% SOL`, dual-CUDA `0` hot spills, L2 eviction audit. |
| **[THE_ISSUE_SURGEON](docs/HOUSE/THE_ISSUE_SURGEON.md)** | Issue triage, Iron Repro Law, and Class A/B/C/D Anti-Band-Aid fixes. |
| **[THE_SEGFAULT_BUTCHER](docs/HOUSE/THE_SEGFAULT_BUTCHER.md)** | Adversarial bug hunts, live `nsys`/`ncu`/`compute-sanitizer`, OOM/race/leak audits. |
| **[AUDITOR_CODE_SIMPLICITY](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)** | Spec/architecture panel (run in parallel with the other 3 Auditors before coding). |
| **[AUDITOR_CODE_MAINTAINABILITY](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)** | Single source of truth, RAII, atomic commits, CUDA/thread safety. |
| **[AUDITOR_CODE_EXTENSIBILITY](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)** | Multi-model boundaries, Rule of Two, public seams, Windows/arch portability. |
| **[AUDITOR_TEST_RIGOR](docs/HOUSE/AUDITOR_TEST_RIGOR.md)** | Real production tests, `cpu-tsan`/`cpu-asan`, `check_cuda_sanitizers.py`, unhappy paths & caps. |

## Canonical `src/` Layout

Keep the layer dependency DAG strictly acyclic:
`core/ -> kernels/ -> lora/ -> nn/ -> models/{common,<family>}/ -> engine/ -> serve/ -> cli/`
(with side-branches `weights/`, `gpu/`, `tier/`, `edit/`, `text/`, `image/` feeding upward without cycles).

- Put one primitive per file pair in `src/nn/`: `tensor.h`, `ctx.h`, `norm.{h,cpp}`, `linear.{h,cpp}`, `mlp.{h,cpp}`, `embedding.{h,cpp}`, `attn.{h,cpp}`, `moe.{h,cpp}`, `head.{h,cpp}`.
- Keep `src/models/common/`, `src/lora/`, `src/edit/`, and `src/text/` 100% model-agnostic with zero family includes (only `src/models/common/registry.cpp` registers families).
- Put each LLM family in `src/models/<family>/` with family-only kernels in `src/models/<family>/kernels/`.
- Declare explicit CMake targets in [CMakeLists.txt](CMakeLists.txt) with zero `GLOB` or `GLOB_RECURSE` on `src/nn/`, `src/lora/`, `src/edit/`, or `src/models/`.

## Pre-Merge Gates & SOTA Verification Matrix

- **Single-command verification gate (SSOT):** Run **`python3 scripts/premerge_gate.py --build <dir> --mode <lint|cpu|gpu|auto>`** (`lint`: `style_scan --strict`, `perf_lint --strict`, all `scripts/test_*.py`; `cpu`: `lint` + 0-skip `ctest -L cpu` under `CUDA_VISIBLE_DEVICES=""` + `5×` `ctest -L mt`; `gpu`: `cpu` + `check_spills.py --strict-hot` + `ctest -L l0` + `check_cuda_sanitizers.py`).

| Layer / Gate | Exact Command | What It Guards & When Agents Must Run It |
| :--- | :--- | :--- |
| **Single-command pre-merge gate** | `python3 scripts/premerge_gate.py --build build/sm89 --mode <lint\|cpu\|gpu\|auto>` | Mandatory before every PR/handoff (`lint` ~20s; `cpu` 0-skip CPU + `5×` `-L mt`; `gpu` adds spills + `-L l0` + CUDA sanitizers). |
| **CPU unit & serve tests** | `cmake --workflow --preset cpu-tests` | Zero-GPU host suite (parsers, registry, tokenizer, HTTP/SSE, scheduler, C API). |
| **Host ASan + LSan + UBSan** | `cmake --workflow --preset cpu-asan` | Memory/UB/leak gate (`scripts/lsan.supp`). Run on parser, HTTP, C ABI, RAII, or memory edits. |
| **Host ThreadSanitizer (`5×`)** | `cmake --workflow --preset cpu-tsan` + `python3 scripts/premerge_gate.py --step ctest-mt --build build/cpu-tsan --repeat 5` | Data-race & lock-order gate across server, scheduler, and concurrency suites. |
| **SASS register spills** | `python3 scripts/check_spills.py build/dev --strict-hot` | Enforces `0` hot spills (`STACK:0 LOCAL:0 0 STL/LDL`) across `sm_86`/`sm_89`/`sm_120`/`sm_120a`. |
| **CUDA sanitizers (GPU)** | `python3 scripts/check_cuda_sanitizers.py --build build/sm89` (`--filter <regex>`) | Auto-discovers `-L l0` GPU tests via CTest JSON (`memcheck+synccheck+racecheck`; targeted `--filter` for fast loops). |
| **VRAM / RSS leak gate** | `python3 scripts/profile_mem.py --repeat 2 --max-vram-leak-mb 0 -- ./build/sm89/seppia bench ...` | Enforces `0 MiB` VRAM/RSS/FD leak across repeated runs. |
| **Nsight Systems / Compute** | `./scripts/profile_nsys.sh -o /mnt/stash4t/tmp/seppia_profile -- ...` / `./scripts/profile_ncu.sh -o /mnt/stash4t/tmp/seppia_ncu -k "<rx>" -- ...` | CUDA Graph replay sanity, idle-gap audit, and Tensor Core / stall-bound roofline profiling. |
| **nsys SQLite budget gate** | `python3 scripts/check_nsys_budget.py --sqlite <trace>.sqlite --expect-pruned-head --baseline <base>.json --max-regress-pct 3.0 --strict` | Fails on live `cudaGraphInstantiate*`, `cudaDeviceSynchronize`, eager storms, forbidden decode fallback kernels, or `> 3%` per-category `ms/rnd` regressions. |
| **Serve greedy & batch identity** | `python3 scripts/check_serve_identity.py --url http://127.0.0.1:8080 --concurrency 4 --long-prompt` | ~45s live-server gate: repeat determinism, `Solo == C=4` batch identity, `Solo-after-C=4` lifecycle, `~1,500`-tok long prefill, and `--save-ref`/`--compare-ref` parity. |

### 1. Static Perf-Lint & Style Scan Rules

Enforced automatically by `python3 scripts/premerge_gate.py --mode lint` (`scripts/perf_lint.py --strict` and `scripts/style_scan.py . --include-tests --strict`):

Red flags blocked by `scripts/perf_lint.py` unless routed through `core/` semantic helpers (reserving `// perf-lint-ok:` strictly for irreducible raw `cudaDeviceSynchronize` barriers):
- `cudaDeviceSynchronize()` anywhere in `src/` or `include/` (`device-sync`).
- Hot-loop `cudaStreamSynchronize()`, `cudaMalloc()`, `cudaFree()`, `cudaMallocAsync()`, `cudaFreeAsync()`, or `cudaMallocManaged()` in `src/nn/`, `src/lora/`, `src/models/`, `src/kernels/`, `src/tier/`, `src/edit/`, or `src/engine/{live,session,validate}.*` (`hot-path-sync-alloc`).
- Hot-path `cudaEventSynchronize()` or raw host-side `.sync()`/`.sync_noexcept()` (`hot-event-sync`): route `Stream` drains through `src/core/cuda_check.h` (`cuda::sync_download`, `cuda::sync_setup`, `cuda::drain_teardown`) and `Event` drains through `src/core/stream.h` (`cuda::sync_download`, `cuda::sync_stage`, `cuda::sync_setup`, `cuda::sync_diagnostic`, `cuda::drain_teardown`).
- `pdl_launch(..., enable_pdl)` / `launch_pdl(..., enable_pdl)` where the target `__global__` kernel (including transitive `__device__` helpers) lacks `pdl_wait()` / `pdl_wait_fenced()` (`pdl-missing-wait`).
- Uncached `cublasLtMatmulAlgoGetHeuristic()` outside `src/kernels/blas/blas.cpp` (`uncached-lt-heuristic`).
- Uncached `getenv()` or `std::getenv()` anywhere in `src/` or `include/` outside `src/cli/`, `src/engine/options.cpp`, and `src/core/os/` (`hot-getenv`).
- Mutable `__device__` global mailboxes in `src/kernels/` (`static-device-mailbox`). Pass caller-owned `Arena` workspace pointers instead.
- Unbounded `PinnedHost`, `MappedHost`, `cudaHostRegister`, `cudaHostAlloc`, or `cudaMallocHost` allocations without checking `ram_available_bytes`, `ram_total_bytes`, `budget`, or `cuda::try_pin()` (`unbounded-pin`).
- Upward layer includes across `kernels/`, `lora/`, `nn/`, `text/`, or `models/common/` (`layer-include-leak`), model-specific predicates/identifiers leaked into shared layers (`model-leak-identifier`), and nested generic-lambda `constexpr` captures in host code that break MSVC/CUDA 12.8 (`msvc-nested-lambda-capture`).

Review requirement enforced by runtime `[seppia:perf]` and code review:
- Never add silent fast-path fallbacks such as graph bypass, non-fused path, or pageable copy without `perf::state().note(...)`.

### 2. Runtime Fast-Path Telemetry

Printed automatically to `stderr` at the end of every generation request:

```text
[seppia:perf] decode_graph=ON(replays=128) spec_graph=ON(replays=34) l2_hints=ON prefill_gemm_pin=ON sliding_l2_split=ON moe_mma=ON kv_format=k8v4 reuse=extend reused=4096 prefilled=128 generated=256 accept=4.20/rnd prefill=0.040s decode=0.880s ttft=0.050s total=0.920s vram=20.48/23.52GiB
```

Red flags to investigate immediately:
- `decode_graph=OFF(...)` or `spec_graph=OFF(...)`: decode fell out of CUDA Graph replay into eager kernel launches.
- `l2_hints=OFF(...)` on CUDA 12.4+ and `sm_86+` where L2 evict-first is supported.
- Unexpected `reuse=none` on a multi-turn conversation that should hit `extend`, `checkpoint`, or `parked`.
- Any `[seppia:perf:warn]` line, including `perf::state().note(...)` fallback alerts such as `pageable_h2d`, `uncached_lt`, or `dequant_fallback`.

### 3. Profiler Red Flags (`profile_nsys.sh` & `profile_ncu.sh`)

Red flags in `nsys stats` / `profile_ncu.sh` or GUI timeline:
- `profile_nsys.sh` CUDA Graph & Sync Sanity Check flagging `cudaGraphLaunch=0` or any `cudaDeviceSynchronize` stall.
- GPU idle gaps above 50 us inside decode or above 5 ms between prefill chunks.
- `nvtx_sum`: `decode_round` significantly larger than `verify_graph + draft_advance`, or unexpected spikes in `prefill_chunk` or `kv_restore`.
- `cuda_gpu_kern_sum`: naive or unfused fallback kernels or cooperative-grid stalls climbing into the top 10.
- `cuda_gpu_mem_time_sum`: large unexpected Host-to-Device or Device-to-Host copy stalls during decode steps.
- `profile_ncu.sh`: `STALL-BOUND` hot kernels (`long_sb`, `short_sb`, `barrier`, `mio`, `lg`) or low `TC%` where Tensor Cores should dominate.
- **Mandatory 2-min real-weight smoke before merging Qwen4 / kernel PRs:**
  1. `python3 scripts/check_serve_identity.py --url http://127.0.0.1:8080 --concurrency 4 --long-prompt` (`repeat`, `Solo == C=4`, `Solo-after-C=4`, `~1,500`-tok prefill).
  2. `python3 scripts/check_nsys_budget.py --sqlite <trace>.sqlite --expect-pruned-head --baseline <base>.json --max-regress-pct 3.0 --strict` (`0` forbidden fallbacks, `0` live graph instantiations/storms, `<= 3%` category delta).

## Fast Local Build & Host Resource Discipline

- **Shared cross-worktree C++/CUDA `ccache`:** Local (`/home/lurenss/.local/bin/ccache` 4.10.2, `CCACHE_DIR=/mnt/stash4t/ccache`) and RTX 3090 (`/media/zuppif/Cancro/inkling-lab/tools/bin/ccache` 4.10.2, `CCACHE_DIR=/media/zuppif/Cancro/ccache`) both enforce `hash_dir = false`, `compression = true`, and `sloppiness = pch_defines,time_macros,include_file_ctime,include_file_mtime,locale` in `ccache.conf`.
  - **Build inside the worktree (`<wt>/build/sm89` or `<wt>/build/sm86`, matching `CMakePresets.json`) — NEVER a sibling `../build-foo` directory.** Sibling build dirs encode the worktree folder name into `-I../wt-name/src` and yield `0%` cross-worktree cache hits; nested `<wt>/build/<preset>` yields ~`100%` direct hits across worktrees.
  - **Set `CCACHE_BASEDIR=/mnt/stash4t` locally (automatic in `sfumato-guard`) and `CCACHE_BASEDIR=<wt>` on 3090.**
  - **Never disable `ccache` globally (`-DCMAKE_CUDA_COMPILER_LAUNCHER=""`)** if a single TU fails — retry only that single `.cu` file directly. Always use `ccache >= 4.10` for CUDA (older `4.5.1` segfaults wrapping `nvcc`). Delete finished worktrees and build directories immediately after merge.
- **Narrow local targets + zero duplicate multi-arch rebuilds:** Build only `--preset sm86` (3090) or `--preset sm89` (4090) with the 1-2 touched library / L0 test targets (`--target test_kernels_*`) during iteration and `BIG_CHIEF_UNSLOP` passes — never re-link full `--target seppia` unless CLI/engine/model wiring changed or running final end-to-end verification. Compile multi-arch spill audits (`sm_86`/`sm_89`/`sm_120a`, `python3 scripts/check_spills.py <build-dir> --strict-hot`) on the fast local 32-core host rather than the 3090 CPU; `BIG_CHIEF_UNSLOP` only recompiles `.cu` files it actually edited. Reserve the 3090 box primarily for GPU execution (`~/.ssh/config` `Host 3090` has `ServerAliveInterval 30` / `ServerAliveCountMax 3`).
- **Physical host guard (`sfumato-guard`) & zero `/tmp` RAM waste:** Wrap every local build (`sfumato-guard build`) and heavy GPU/RAM run (`sfumato-guard gpu`) in `/home/lurenss/.local/bin/sfumato-guard` (separate `/tmp/sfumato_build.lock` + `/tmp/sfumato_gpu.lock` + atomic `/tmp/sfumato_admit.lock` with peer-aware `MemAvailable` admission, 14 GiB / 38 GiB cgroup cap, 0 swap, live host-RAM watchdog, `NVME_TMP=/mnt/stash4t/tmp`, automatic `CCACHE_BASEDIR` + C/C++/CUDA `ccache` launchers). Never place worktrees, build directories, or `--kv-disk` caches in `/tmp` (`tmpfs` = RAM); use NVMe (`/mnt/stash4t/seppia-wt/` locally; `/media/zuppif/Cancro/inkling-lab/` on 3090 serialized via `flock /tmp/seppia_3090_build.lock` and `flock /tmp/seppia_3090_gpu.lock`).
- **Targeted `compute-sanitizer` only:** Run `--tool racecheck` or `--tool synccheck` only on focused L0 kernel tests (`test_kernels_*`, `test_models_lora_fold`) — never full multi-block lifecycle tests. Use `--tool memcheck` for lifecycle tests.

## Pre-Code and Test Discipline

- Inspect actual current code paths, default values, metadata, and callers before editing rather than trusting prior summaries.
- Register-audit every touched CUDA kernel at full production shapes with `cuobjdump` and `ptxas` (`scripts/check_spills.py --strict-hot`) for `0` spills and `0` SASS `STL`/`LDL` across CUDA `12.8` and `13.4`.
- Keep all code portable across Linux GCC `-Wall -Wextra -Werror`, Windows MSVC `/W4`, and CUDA 12.8+ with no nested generic-lambda `constexpr` captures.
- Every benchmark or comparison MUST be strictly apples-to-apples on identical task, inputs, context length, quantization mode, and measured hardware.
- **Fail-Closed 6-Gate Sequence (Mandatory for Perf / Architecture PRs):**
  1. **Pre-Code Gate:** Audit competing engines + live `nsys`/`ncu` roofline and pass the 3-Auditor paper gate (`>= 9.0 / 10`) before editing code.
  2. **Static & Host Gates:** Clear `scripts/premerge_gate.py --mode lint` (`style_scan --strict`, `perf_lint --strict`, all script tests) plus `cpu-tests`, `cpu-asan`, and `5×` `cpu-tsan`.
  3. **Silicon, Hygiene & Live Workload Gates:** Clear `0` hot spills across CUDA `12.8` + `13.4` (`check_spills.py --strict-hot`), `check_cuda_sanitizers.py`, `validate --compare-logits`, `0 MiB` VRAM/RSS leak (`profile_mem.py`), `BIG_CHIEF_UNSLOP` pre-PR audit, and live full-workload verification (solo + concurrent batching + long-context prefill/warm-TTFT) with `0` `[seppia:perf:warn]` and `< 5 ms` post-decode stall.
