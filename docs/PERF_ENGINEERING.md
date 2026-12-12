# Performance Engineering & Observability

`seppia` ships four lightweight tools so silent fast-path fallbacks, CUDA graph drops, GPU pipeline stalls, kernel bottlenecks, and pageable copy traps never go unnoticed:

1. **Runtime `[seppia:perf]` telemetry + NVTX3 ranges** — printed automatically on every generation request.
2. **Static `scripts/perf_lint.py`** — sub-second CI/local analyzer catching hot-path syncs, allocs, PDL races, static device mailboxes, uncached cuBLASLt calls, and `std::getenv` leaks.
3. **1-command `scripts/profile_nsys.sh`** — NVIDIA Nsight Systems timeline capture + plain-English summary tables + CUDA Graph & Sync Sanity Check.
4. **1-command `scripts/profile_ncu.sh`** — NVIDIA Nsight Compute single-pass kernel roofline & warp-stall table.

---

## 1. Runtime Fast-Path Telemetry (`[seppia:perf]`)

Every generation request writes one structured summary line to `stderr`:

```text
[seppia:perf] decode_graph=ON spec_graph=ON l2_hints=ON prefill_gemm_pin=ON sliding_l2_split=ON moe_mma=ON kv_format=k8v4 reuse=extend reused=4096 prefilled=128 generated=256 accept=4.20/rnd prefill=0.040s decode=0.880s ttft=0.050s total=0.920s
```

### Fields

| Field | Meaning |
|---|---|
| `decode_graph`, `spec_graph`, `l2_hints`, `prefill_gemm_pin`, `sliding_l2_split`, `moe_mma` | Fast-path gates: `ON`, `OFF(<reason>)`, or `N/A`. |
| `kv_format` | Active full-attention KV format (`bf16`, `fp8`, `int8`, `k8v4`, `int4`, `fp4`, `tq4`, `tq3`, `seal4`, `seal42`, `seal3`, `seal2`). |
| `reuse`, `reused`, `prefilled` | Prefix cache hit mode (`extend`, `checkpoint`, `parked`, `none`) and token counts. |
| `generated`, `accept` | Output tokens and average accepted tokens per speculative round. |
| `prefill`, `decode`, `ttft`, `total` | Wall-clock stage durations in seconds (lower is better). |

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
python3 scripts/perf_lint.py

# Full breakdown by rule & file (exits 0)
python3 scripts/perf_lint.py --report
```

### Rules Checked

- `device-sync`: `cudaDeviceSynchronize()` anywhere in `src/` or `include/`.
- `hot-path-sync-alloc`: `cudaStreamSynchronize()`, `cudaMalloc()`, `cudaFree()`, `cudaMallocAsync()`, `cudaFreeAsync()`, or `cudaMallocManaged()` in runtime hot-path files (`src/nn/`, `src/models/`, `src/kernels/`, `src/tier/`, `src/engine/{live,session,validate}.*`).
- `hot-event-sync`: raw `cudaEventSynchronize()` or host-side value-member `.sync()` / `.sync_noexcept()` in runtime hot-path files outside `__global__`/`__device__` bodies — route justified staging, readback, and teardown barriers through `cuda::sync_download`, `cuda::sync_stage`, `cuda::sync_setup`, `cuda::sync_diagnostic`, or `cuda::drain_teardown` (`src/core/stream.h`).
- `pdl-missing-wait`: `pdl_launch(kernel, ..., enable_pdl)` or `launch_pdl(kernel, ..., enable_pdl)` where `enable_pdl` is not literal `false`/`0` and the target `__global__` kernel (including local `auto fn = kernel<...>` aliases and transitive `__device__` helpers) never calls `pdl_wait()`, `pdl_wait_fenced()`, or `griddepcontrol.wait` — prevents `sm_90`/`sm_120` PDL read-before-write races.
- `uncached-lt-heuristic`: `cublasLtMatmulAlgoGetHeuristic()` outside `src/kernels/blas/blas.cpp`.
- `hot-getenv`: uncached `getenv()` / `std::getenv()` anywhere outside `src/cli/`, `src/engine/options.cpp`, and `src/core/os/`.
- `static-device-mailbox`: mutable `__device__` global arrays in `src/kernels/` (must come from caller-owned Arena workspace).
- `unbounded-pin`: `PinnedHost` / `MappedHost` / `cudaHostRegister` / `cudaHostAlloc` / `cudaMallocHost` without checking host memory budget (`ram_available_bytes` / `ram_total_bytes` / `budget`).

### Zero-Pragma Cold-Path Helpers

Do not annotate routine cold-path syncs or pinned allocations with inline `// perf-lint-ok:` pragmas. Use `src/core/` semantic helpers (`cuda::sync_download`, `cuda::sync_stage`, `cuda::sync_setup`, `cuda::sync_diagnostic`, `cuda::drain_teardown`, `cuda::try_pin`). Reserve `// perf-lint-ok: <reason>` strictly for genuinely irreducible `cudaDeviceSynchronize()` barriers (`core/heap.cpp` VMM teardown and `cli/bench.cpp` timing fence).

GitHub Actions runs `python3 scripts/perf_lint.py` automatically on every PR touching `src/` or `include/` via `.github/workflows/perf-lint.yml`.

---

## 3. 1-Command Nsight Systems Profiler (`scripts/profile_nsys.sh`)

Wraps any `seppia` command with `nsys profile` (`cuda,nvtx,osrt`, `--cuda-graph-trace=node`, and CUDA memory tracking) and prints summary tables for GPU kernels, H2D/D2H memory copy stalls, host CUDA API calls, NVTX stages, and an automated CUDA Graph & Sync Sanity Check:

```bash
# Install Nsight Systems CLI on Debian/Ubuntu if not present
sudo apt install nsight-systems-cli

# Profile a quick bench run (with DSpark drafter ON)
scripts/profile_nsys.sh -o /tmp/seppia_bench -- \
  ./build/seppia bench /path/to/Inkling-2-Mini --spec --tokens 128 --runs 1
```

### Reading the Output

1. **`nvtx_sum`** — Wall time spent in `prefill_chunk`, `verify_graph`, `draft_advance`, `kv_park`, `kv_restore`, and `vision_encode`.
2. **`cuda_gpu_kern_sum`** — Top GPU kernels by total time (`%`). Watch for cooperative-grid stalls, tail-wave GEMVs, or unfused fallback kernels climbing into the top 10.
3. **`cuda_gpu_mem_time_sum`** — Host↔Device copy stalls (`HtoD`, `DtoH`). Unexpected transfers during decode point to pageable RAM copies or missing pinned staging.
4. **`cuda_api_sum`** — Host-side CUDA runtime API call counts and durations (`cudaGraphLaunch`, `cudaLaunchKernel`, `cudaLaunchKernelExC`, `cudaStreamSynchronize`, `cudaDeviceSynchronize`).
5. **CUDA Graph & Sync Sanity Check** — Concise post-summary block parsed from `cuda_api_sum` CSV reporting `cudaGraphLaunch` calls, eager `cudaLaunchKernel` / `cudaLaunchKernelExC` counts, and top sync calls (`cudaStreamSynchronize`, `cudaDeviceSynchronize`). Automatically flags when `cudaGraphLaunch == 0` while eager kernel launches dominate or when any `cudaDeviceSynchronize` stall occurs.
6. Open `<output>.nsys-rep` in the Nsight Systems GUI to inspect GPU idle bubbles visually.

---

## 4. 1-Command Nsight Compute Kernel Profiler (`scripts/profile_ncu.sh`)

Wraps any GPU binary or benchmark with a single-pass `ncu` capture (`--target-processes all --graph-profiling node --replay-mode kernel` across 21 verified roofline, pipe-utilization, occupancy, register, and warp-stall metrics) and prints a plain-English summary table:

```bash
# Profile a specific kernel regex inside an L0 test or benchmark
scripts/profile_ncu.sh -o /tmp/ncu_moe -k "moe_down|moe_up" -n 10 -s 2 -- \
  ./build/sm89/test_kernels_moe_experts

# Profile top kernels from a short bench run
scripts/profile_ncu.sh -o /tmp/ncu_decode -n 20 -- \
  ./build/sm89/seppia bench /path/to/Inkling-2-Mini --suite smoke --tokens 16 --runs 1
```

### Reading the Output

The summary table reports `Kernel | Time(us) | SM% | DRAM% | L2% | L1% | TC% | FMA% | XU% | LSU% | Occ% | Regs | Top-2 Stalls | Bottleneck` (`MEM-BOUND` / `COMPUTE-BOUND` / `STALL-BOUND`):

- **`MEM-BOUND`** (`max(DRAM%, L2%, L1%, LSU%) >= 60%`): DRAM/cache/LSU bandwidth saturated — delete HBM traffic by fusing producer/consumer passes or tightening cache eviction policies.
- **`COMPUTE-BOUND`** (`max(SM%, TC%, FMA%, XU%) >= 60%`): Math/Tensor Core pipe saturated — look at `TC%` vs `FMA%`/`XU%` to verify math lives on Tensor Cores rather than scalar ALU/SFU.
- **`STALL-BOUND`**: Neither memory nor compute pipes are saturated — inspect **Top-2 Stalls** (`long_sb`, `short_sb`, `barrier`, `mio`, `lg`, `math_pipe`, `not_sel`) and `Occ%`/`Regs` to remove dependency chains, bank conflicts, or occupancy cliffs.
- If `/proc/driver/nvidia/params` reports `RmProfilingAdminOnly != 0` for non-root users, the script stops immediately with the exact `NVreg_RestrictProfilingToAdminUsers=0` modprobe fix.
