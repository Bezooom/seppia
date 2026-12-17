# Performance Engineering & Observability

`seppia` ships six lightweight tools so silent fast-path fallbacks, CUDA graph drops, GPU pipeline stalls, register spills, warp races, and host-RAM/VRAM leaks never go unnoticed:

1. **Runtime `[seppia:perf]` telemetry + NVTX3 ranges** — printed automatically on every generation request.
2. **Static `scripts/perf_lint.py`** — sub-second CI/local analyzer catching hot-path syncs, allocs, PDL races, static device mailboxes, uncached cuBLASLt calls, layer/model leaks, and MSVC lambda traps.
3. **1-command `scripts/profile_nsys.sh`** — NVIDIA Nsight Systems timeline capture + plain-English summary tables + CUDA Graph & Sync Sanity Check.
4. **1-command `scripts/profile_ncu.sh`** — NVIDIA Nsight Compute single-pass kernel roofline & warp-stall table.
5. **Static `scripts/check_spills.py`** — Law 4 zero-spill gate via `cuobjdump --dump-resource-usage` + `--dump-sass` (`STACK`, `LOCAL`, `STL`, `LDL`).
6. **`scripts/check_cuda_sanitizers.py` & `scripts/profile_mem.py`** — CTest-discovered CUDA `memcheck`/`synccheck`/`racecheck`/`initcheck` runner and Linux host-RAM/disk-I/O/VRAM leak scorecard with cgroup & `vram_balloon` stress caps.

---

## 1. Runtime Fast-Path Telemetry (`[seppia:perf]`)

Every generation request writes one structured summary line to `stderr`:

```text
[seppia:perf] decode_graph=ON(replays=128) spec_graph=ON(replays=34) l2_hints=ON prefill_gemm_pin=ON sliding_l2_split=ON moe_mma=ON kv_format=k8v4 reuse=extend reused=4096 prefilled=128 generated=256 accept=4.20/rnd prefill=0.040s decode=0.880s ttft=0.050s total=0.920s vram=20.48/23.52GiB
```

### Fields

| Field | Meaning |
|---|---|
| `decode_graph`, `spec_graph` | CUDA Graph replay gates: `ON(replays=N)`, `ON(replays=N,partial=<reason>)`, `ON`, `OFF(<reason>)`, or `N/A`. |
| `l2_hints`, `prefill_gemm_pin`, `sliding_l2_split`, `moe_mma` | Fast-path gates: `ON`, `OFF(<reason>)`, or `N/A`. |
| `kv_format` | Active full-attention KV format (`bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3`, `seal4`, `seal42`, `seal3`, `seal2`). |
| `reuse`, `reused`, `prefilled` | Prefix cache hit mode (`extend`, `checkpoint`, `parked`, `none`) and token counts. |
| `generated`, `accept` | Output tokens and average accepted tokens per speculative round. |
| `prefill`, `decode`, `ttft`, `total` | Wall-clock stage durations in seconds (lower is better). |
| `vram` | Live GPU VRAM usage over total device VRAM (`vram=X.XX/Y.YYGiB`, omitted when total is unavailable). |

Whenever any fast-path gate unexpectedly drops to `OFF` or a fallback note fires, `seppia` emits a `[seppia:perf:warn]` line explaining why.

### Adding a New Fallback Hook

Include `"core/perf.h"` and add one line on the slow path (zero cost on the fast path):

```cpp
#include "core/perf.h"

seppia::perf::state().note("my_fallback_tag", "plain-English reason this slow path ran");
```

### NVTX3 Ranges

When `<nvtx3/nvToolsExt.h>` is present at build time (standard CUDA Toolkit, header-only), `seppia::perf::Range` automatically labels `prefill_chunk`, `decode_step`, `verify_graph`, `draft_advance`, `kv_park`, `kv_restore`, and `vision_encode` in Nsight Systems timelines with zero overhead when no profiler is attached.

---

## 2. Static Perf-Lint (`scripts/perf_lint.py`)

Stdlib-only Python static analyzer scanning `src/` and `include/` in < 1 s with **zero baseline file and zero file-level exemptions**.

```bash
# CI gate (default & --strict): fail (exit 1) on ANY violation
python3 scripts/perf_lint.py --strict

# Full breakdown by rule & file (exits 0)
python3 scripts/perf_lint.py --report
```

### Rules Checked

- `device-sync`: `cudaDeviceSynchronize()` anywhere in `src/` or `include/`.
- `hot-path-sync-alloc`: `cudaStreamSynchronize()`, `cudaMalloc()`, `cudaFree()`, `cudaMallocAsync()`, `cudaFreeAsync()`, or `cudaMallocManaged()` in runtime hot-path files (`src/nn/`, `src/lora/`, `src/models/`, `src/kernels/`, `src/tier/`, `src/edit/`, `src/engine/{live,session,validate}.*`).
- `hot-event-sync`: raw `cudaEventSynchronize()` or host-side value-member `.sync()` / `.sync_noexcept()` in runtime hot-path files outside `__global__`/`__device__` bodies — route justified staging, readback, and teardown barriers through semantic helpers (`src/core/cuda_check.h` for `Stream` overloads; `src/core/stream.h` for `Event` overloads).
- `pdl-missing-wait`: `pdl_launch(kernel, ..., enable_pdl)` or `launch_pdl(kernel, ..., enable_pdl)` where `enable_pdl` is not literal `false`/`0` and the target `__global__` kernel (including local `auto fn = kernel<...>` aliases and transitive `__device__` helpers) never calls `pdl_wait()`, `pdl_wait_fenced()`, or `griddepcontrol.wait` — prevents `sm_90`/`sm_120` PDL read-before-write races.
- `uncached-lt-heuristic`: `cublasLtMatmulAlgoGetHeuristic()` outside `src/kernels/blas/blas.cpp`.
- `hot-getenv`: uncached `getenv()` / `std::getenv()` anywhere outside `src/cli/`, `src/engine/options.cpp`, and `src/core/os/`.
- `static-device-mailbox`: mutable `__device__` global arrays in `src/kernels/` (must come from caller-owned `Arena` workspace).
- `unbounded-pin`: `PinnedHost` / `MappedHost` / `cudaHostRegister` / `cudaHostAlloc` / `cudaMallocHost` in `PIN_DIRS` (`src/nn/`, `src/lora/`, `src/models/`, `src/tier/`, `src/edit/`, `src/engine/{live,session,validate}.*`) without checking host memory budget (`ram_available_bytes` / `ram_total_bytes` / `budget` / `cuda::try_pin()`).
- `layer-include-leak`: upward `#include` violations across `src/kernels/`, `src/lora/`, `src/nn/`, `src/text/`, and `src/models/common/` (excluding `src/models/common/registry.cpp`).
- `model-leak-identifier`: model-specific predicates (`is_inkling*`, `is_qwen*`, `has_dspark*`, etc.) or hardcoded family identifiers/special-token names leaked into `src/kernels/`, `src/lora/`, `src/nn/`, `src/text/`, or `src/models/common/`.
- `msvc-nested-lambda-capture`: nested generic-lambda `constexpr` captures in host code that fail on Windows MSVC / CUDA 12.8.

### Zero-Pragma Cold-Path Helpers

Do not annotate routine cold-path syncs or pinned allocations with inline `// perf-lint-ok:` pragmas. Route them through `src/core/` semantic helpers:
- **`Stream` drains (`src/core/cuda_check.h`):** `cuda::sync_download(Stream)`, `cuda::sync_setup(Stream)`, `cuda::drain_teardown(Stream)`.
- **`Event` drains (`src/core/stream.h`):** `cuda::sync_download(const Event&)`, `cuda::sync_stage(const Event&)`, `cuda::sync_setup(const Event&)`, `cuda::sync_diagnostic(const Event&)`, `cuda::drain_teardown(const Event&)`.
- **Budget-checked pinning (`src/core/memory.h`):** `cuda::try_pin()`, `cuda::try_map()`.

Reserve `// perf-lint-ok: <reason>` strictly for genuinely irreducible `cudaDeviceSynchronize()` barriers — currently only cold VMM teardown before `cuMemUnmap` in `src/core/heap.cpp:373`.

GitHub Actions runs `python3 scripts/premerge_gate.py --mode lint` (including `style_scan.py --strict`, `perf_lint.py --strict`, and Python linter self-tests) automatically on every PR via `.github/workflows/ci.yml`.

---

## 3. 1-Command Nsight Systems Profiler (`scripts/profile_nsys.sh`)

Wraps any `seppia` command with `nsys profile` (`cuda,nvtx,osrt`, `--cuda-graph-trace=node`, and CUDA memory tracking) and prints summary tables for GPU kernels, H2D/D2H memory copy stalls, host CUDA API calls, NVTX stages, and an automated CUDA Graph & Sync Sanity Check:

```bash
# Install Nsight Systems CLI on Debian/Ubuntu if not present
sudo apt install nsight-systems-cli

# Use an NVMe scratch dir (not RAM-backed /tmp on workstations)
scripts/profile_nsys.sh -o /mnt/stash4t/tmp/seppia_bench -- \
  ./build/sm89/seppia bench /path/to/Inkling-2-Mini --spec --tokens 128 --runs 1
```

### Reading the Output

1. **`nvtx_sum`** — Wall time spent in `prefill_chunk`, `verify_graph`, `draft_advance`, `kv_park`, `kv_restore`, and `vision_encode`.
2. **`cuda_gpu_kern_sum`** — Top GPU kernels by total time (`%`). Watch for cooperative-grid stalls, tail-wave GEMVs, or unfused fallback kernels climbing into the top 10.
3. **`cuda_gpu_mem_time_sum`** — Host<->Device copy stalls (`HtoD`, `DtoH`). Unexpected transfers during decode point to pageable RAM copies or missing pinned staging.
4. **`cuda_api_sum`** — Host-side CUDA runtime API call counts and durations (`cudaGraphLaunch`, `cudaLaunchKernel`, `cudaLaunchKernelExC`, `cudaStreamSynchronize`, `cudaDeviceSynchronize`).
5. **CUDA Graph & Sync Sanity Check** — Concise post-summary block parsed from `cuda_api_sum` CSV reporting `cudaGraphLaunch` calls, eager `cudaLaunchKernel` / `cudaLaunchKernelExC` counts, and top sync calls (`cudaStreamSynchronize`, `cudaDeviceSynchronize`). Automatically flags when `cudaGraphLaunch == 0` while eager kernel launches dominate or when any `cudaDeviceSynchronize` stall occurs.
6. Open `<output>.nsys-rep` in the Nsight Systems GUI to inspect GPU idle bubbles visually.

### Automated 2-Min Real-Weight Smoke (`check_nsys_budget.py` & `check_serve_identity.py`)

Mandatory before merging Qwen4 or kernel PRs:
1. `python3 scripts/check_serve_identity.py --url http://127.0.0.1:8080 --concurrency 4 --long-prompt` — verifies repeat determinism, `Solo == C=4` batch identity, `Solo-after-C=4` lifecycle, `~1,500`-token prefill, and optional `--save-ref`/`--compare-ref` parity (~45s on 3090).
2. `python3 scripts/check_nsys_budget.py --sqlite <trace>.sqlite --expect-pruned-head --baseline <base>.json --max-regress-pct 3.0 --strict` — fails on live `cudaGraphInstantiate*`, `cudaDeviceSynchronize`, eager storms, forbidden decode fallbacks (`pad_bf16_n`, `dequant_8bit_rows`, `dequant_s8tc_bf16`, `cublasLt`/`ampere_s16816gemm`/`cutlass::Kernel2`, `prefill_scan_wy`/`wgemm_q8`, unpruned `s8tc_q6k_{argmax,topk}`), or `> 3%` per-category `ms/rnd` regressions.

### Hard Kernel Concurrency & Arch Invariants

- Never share process-global mutable scratch (e.g. `q8_scratch_for_current_device()`) across concurrent CUDA streams (`main_stream` vs `aux_stream`/`bg_stream`).
- Never compute worklist slot indices via `atomicAdd` independently across multiple CTAs (single-CTA worklist or deterministic rank only).
- Gate `ld.relaxed.gpu.global` (`pdl_load_gpu_relaxed_*`) strictly on `__CUDA_ARCH__ >= 900` — never emit `LDG.E.STRONG.GPU` L1-bypassing loads on `sm_86`/`sm_89` inside inner MMA loops.

---

## 4. 1-Command Nsight Compute Kernel Profiler (`scripts/profile_ncu.sh`)

Wraps any GPU binary or benchmark with a single-pass `ncu` capture (`--target-processes all --graph-profiling node --replay-mode kernel` across 21 verified roofline, pipe-utilization, occupancy, register, and warp-stall metrics) and prints a plain-English summary table:

```bash
# Profile a specific kernel regex inside an L0 test or benchmark
scripts/profile_ncu.sh -o /mnt/stash4t/tmp/ncu_moe -k "moe_down|moe_up" -n 10 -s 2 -- \
  ./build/sm89/test_kernels_moe_experts

# Profile top kernels from a short bench run
scripts/profile_ncu.sh -o /mnt/stash4t/tmp/ncu_decode -n 20 -- \
  ./build/sm89/seppia bench /path/to/Inkling-2-Mini --suite smoke --tokens 16 --runs 1
```

### Reading the Output

The summary table reports `Kernel | Time(us) | SM% | DRAM% | L2% | L1% | TC% | FMA% | XU% | LSU% | Occ% | Regs | Top-2 Stalls | Bottleneck` (`MEM-BOUND` / `COMPUTE-BOUND` / `STALL-BOUND`):

- **`MEM-BOUND`** (`max(DRAM%, L2%, L1%, LSU%) >= 60%`): DRAM/cache/LSU bandwidth saturated — delete HBM traffic by fusing producer/consumer passes or tightening cache eviction policies.
- **`COMPUTE-BOUND`** (`max(SM%, TC%, FMA%, XU%) >= 60%`): Math/Tensor Core pipe saturated — look at `TC%` vs `FMA%`/`XU%` to verify math lives on Tensor Cores rather than scalar ALU/SFU.
- **`STALL-BOUND`**: Neither memory nor compute pipes are saturated — inspect **Top-2 Stalls** (`long_sb`, `short_sb`, `barrier`, `mio`, `lg`, `math_pipe`, `not_sel`) and `Occ%`/`Regs` to remove dependency chains, bank conflicts, or occupancy cliffs.
- If `/proc/driver/nvidia/params` reports `RmProfilingAdminOnly != 0` for non-root users, the script stops immediately with the exact `NVreg_RestrictProfilingToAdminUsers=0` modprobe fix.

---

## 5. Static Register-Spill Gate (`scripts/check_spills.py`)

Build-time Law 4 zero-spill gate scanning `.cu.o` objects, static libraries, binaries, or build directories across every compiled arch (`sm_86`, `sm_89`, `sm_120`, `sm_120a`) using `cuobjdump --dump-resource-usage` (`REG`, `SHARED`, `STACK`, `LOCAL`) and `cuobjdump --dump-sass` (counting exact `STL` and `LDL` local-memory instructions):

```bash
# Report all spilling kernels in a build directory (exits 0)
python3 scripts/check_spills.py build/dev

# Strict hot-path gate: exit 1 if ANY non-allowlisted hot kernel has STACK/LOCAL/STL/LDL > 0
python3 scripts/check_spills.py build/dev --strict-hot

# Strict gate on every kernel including cold allowlisted kernels
python3 scripts/check_spills.py build/dev --strict-all

# Filter to one arch, substring, include test_*.cu.o, print all entries, or emit JSON
python3 scripts/check_spills.py build/dev --arch sm_120a --filter moe --all --json build/dev/spills.json
```

### Key Flags & Behavior
- `paths`: one or more `.cu.o` files, binaries, or build directories (recursively discovers `*.cu.o`, excluding `test_*` unless `--include-tests` is passed).
- `--strict-hot`: fails (exit `1`) if any hot kernel has `STACK`, `LOCAL`, `STL`, or `LDL` > `0`.
- `--strict-all`: fails (exit `1`) if any kernel (including `COLD_ALLOWLIST` cold/calibration/weight-packing/RoPE-table kernels) spills.
- `--arch <sm_XX>` (repeatable), `--filter <substr>`, `--all`, `--include-tests`, `--json <path>`, `--cuobjdump <path>`, `--jobs <N>`.
- Always run `--strict-hot` on multi-arch builds (`--preset dev`) across **both CUDA `12.8` and CUDA `13.4`** before merging `.cu`/`.cuh` edits.

---

## 6. GPU Sanitizer Sweep (`scripts/check_cuda_sanitizers.py`) & Memory Profiler (`scripts/profile_mem.py`)

### CUDA Compute-Sanitizer Sweep (`scripts/check_cuda_sanitizers.py`)

Auto-discovers every CTest `-L l0` GPU test via `ctest --show-only=json-v1`, honors exit-77 skips, passes `--fast` to `sanitizer_fast`-labeled tests, and runs `compute-sanitizer --error-exitcode 1` across `memcheck`, `synccheck`, and `racecheck` by default (`--full` adds `initcheck` and `--leak-check full`):

```bash
# Auto-detects build/sm89, build/sm86, build/dev, or build; or pass an explicit directory
python3 scripts/check_cuda_sanitizers.py build/sm89
python3 scripts/check_cuda_sanitizers.py --build build/dev --filter "moe|attn"
python3 scripts/check_cuda_sanitizers.py --build build/sm89 --full
```

### Host RAM, Disk I/O & VRAM Leak Scorecard (`scripts/profile_mem.py`)

Linux `/proc` + cgroup v2 (`systemd-run`) + NVML profiler measuring wall time, peak RSS/PSS/PrivateDirty, swap, cgroup peak, major/minor page faults, disk read/write MB, syscall I/O, FDs/VMAs/threads/orphans, and baseline/peak/delta/leak GPU VRAM across repeated runs, with optional hard RAM (`--ram-cap`) and VRAM (`--vram-leave-mib` via `build/<preset>/vram_balloon`) caps:

```bash
# Cold + warm repeat profile with strict 0 MiB VRAM leak and 0 MB swap gates
python3 scripts/profile_mem.py --repeat 2 --forbid-nonzero --forbid-oom --forbid-orphans \
  --max-swap-mb 0 --max-vram-leak-mb 0 --warm-max-write-mb 1 -- \
  ./build/sm89/seppia bench /path/to/MODEL --suite smoke --tokens 32 --runs 1

# Tight host-RAM + VRAM stress profile (Linux cgroup v2 + vram_balloon)
python3 scripts/profile_mem.py --ram-cap 16G --vram-leave-mib 12288 \
  --balloon-bin ./build/sm89/vram_balloon --json /mnt/stash4t/tmp/mem.json -- \
  ./build/sm89/seppia bench /path/to/MODEL --suite smoke --tokens 32 --runs 1
```

Key flags: `--ram-cap <size>`, `--vram-leave-mib <MiB>`, `--balloon-bin <path>`, `--gpu-index <N>`, `--poll-ms <ms>`, `--repeat <N>`, `--timeout-s <s>`, `--json <path>`, `--quiet-cmd`, `--keep-orphans`, `--forbid-nonzero`, `--forbid-oom`, `--forbid-orphans`, plus numeric pass/fail gates `--max-{wall-s,rss-mb,pss-mb,swap-mb,major-faults,minor-faults,read-mb,write-mb,rchar-mb,wchar-mb,vram-mb,vram-delta-mb,vram-leak-mb,fds,vmas,threads,syscw}` and warm-run gates `--warm-max-{write-mb,wall-s,major-faults,read-mb,rss-mb}`.
