# Seppia C++20 / CUDA Coding Style

**Single source of truth** for all code, architecture, and review standards across `seppia` (`core/`, `weights/`, `gpu/`, `kernels/`, `lora/`, `nn/`, `edit/`, `models/`, `tier/`, `text/`, `image/`, `engine/`, `serve/`, `cli/`). Every human contributor and House agent audits against this document first.

Distilled from **TigerBeetle `TIGER_STYLE`** (explicit bounds, assertions, units), **Go / Rust / Abseil** (zero-stutter naming), and **FlashInfer / llama.cpp / vLLM** (RAII GPU resources, zero hot-loop stalls).

---

## 1. Structural Design Principles (Code Judo First)

Do not accept messy code merely because it works. Always prioritize structural simplification over cosmetic polish:

1. **Code Judo first:** Before adding flags, modes, or helper layers, reframe the data or state model so whole branches, helpers, or layers disappear. Deleting complexity always beats rearranging it.
2. **Split when necessary (Seam Test, `~1,000`-line smoke alarm):** Treat `~1,000` lines as a smoke alarm, not a mechanical knife. **Split when a file holds multiple independent domains or lifecycle phases that share almost no state (each subfile is idiomatic and self-contained). Keep one file when splitting would force a fat `internal.h`, chop one linear forward pass across tabs, or break NVCC inlining.** Never drag a private `.cpp`-local class into an `internal.h` just to split its methods across files — extract ONLY pure, stateless free-function subfiles and keep the stateful implementation private in one `.cpp` file. When splitting, keep one unchanged public header and zero-stutter subfolder names (never `os/os.cpp` or `lora/lora.cpp`):

   | Case | Decision | Why |
   | :--- | :--- | :--- |
   | `core/os.h` + `core/os/{fs,mem,proc,term}.cpp` | **Split** | 4 unrelated OS domains sharing near-zero state; each subfile implements pure functions from `core/os.h` with zero `internal.h`. |
   | `models/inkling2/{decode,prefill,spec,state,load}.cpp` | **Split** | Distinct execution/lifecycle phases (weight loading, KV state, chunked prefill, decode loop, speculative verify). |
   | `models/qwen4/forward.cpp`, `kernels/attn/decode_seal.cu`, `kernels/moe/up.cu` | **Keep one file** | Cohesive neural forward pass or tightly coupled PTX/CUDA `__device__` kernels; cross-TU splits break inlining and risk register spills. |

   - **Never split mechanically:** Never create artificial compound files (`batch_pool.cpp`, `dspark_load.cpp`) just to push a cohesive file under `1,000` LOC, and never fold across a `_host` vs CUDA CMake target boundary (`load_host.{h,cpp}`, `engram_host.{h,cpp}`, `logprob_math`/`logprob_capture`, `cli/{plan_core,warm,ppl_eval,serve_args}`, `dflash2_config.cpp`) or an NVCC template-instantiation compile split (`decode_seal.cu`/`decode_seal_low.cu`).
   - **4-File Folder Graduation Rule:** When a component root (`src/<comp>/`, `src/kernels/<cat>/`, `src/models/<dir>/` — max 1 subfolder level, `>= 10` files) accumulates `>= 4` implementation files (`.cpp`/`.cu`, excluding mandatory target/arch splits `*_host.cpp`, `*_120a.cu`, and CPU-test helper splits `*_core`/`*_eval`/`*_args`/`*_math`) sharing a first `_` token (counting `<prefix>.{cpp,cu}` + `<prefix>_*.{cpp,cu}`), graduate them into ONE `<prefix>/` subfolder with zero-stutter leaves (`dispatch.cu`, `run.cpp` — never `<dir>/<dir>.{cu,cpp,h}`), keeping the public `.h` at the parent root (`core/os.h` + `core/os/*.cpp` pattern). Keep sibling subfolders on a single orthogonal axis (e.g., `{sdpa,gqa,qsa,mla,kv}/`).

3. **Zero scattered special-case `if`s (and honest enums vs. bools):** Never bolt ad-hoc conditionals, multi-boolean flag soup, or model-specific checks (`if (is_qwen4)`) onto shared layers. Push policy into one typed plan/policy struct, state machine, or dedicated module (`gpu::Paths`, `weights::Policy`, `models::Family`). Use `enum class` for 3+ mutually exclusive states (`ReuseMode`, `FinishReason`, `ArchFamily`, `AdapterKind`) where booleans allow impossible combinations — never wrap a plain 2-state yes/no (`bool use_cuda_graphs`) in a ceremony `enum class`.
4. **Direct, boring code & the 3-Question Wrapper Bar:** Reject brittle "magic" abstractions, `utils/` dumps, and pass-through wrappers. A wrapper earns its place **only** if it:
   - Enforces a resource lifetime or invariant via RAII (`cuda::Heap`, `cuda::Arena`, `cuda::DeviceBuffer`, `cuda::Uploader`, `Bump`, `nn::Ctx::Scope`);
   - Isolates a hard OS / ABI / compiler boundary (`core/os.h`, `extern "C"`, NVCC-free `.h` over `.cu`); or
   - Collapses duplicated error-prone invariants into one verified primitive (`pdl_wait_fenced()`, `WeightTile<Fmt>`).
   - **Kill on sight:** 1-line pass-through forwarders, speculative virtual hierarchies (`IAdapter` / `Manager` / `Factory`) for 2–3 closed variants (use `enum class` + value `struct` + exhaustive `switch`), and splitting a linear 40-line `validate -> plan -> launch` path into single-caller methods.
5. **Explicit typed boundaries & zero hidden `this` state smuggling:** Eliminate unnecessary `std::optional` (keep it for genuinely nullable lookups/overrides like `cuda::try_pin()` or optional CLI overrides; avoid it when a clear default or enum removes branching), type-punning boundary hacks (`void*`, `reinterpret_cast`, `const_cast` — OS/C-ABI handles, `uintptr_t` keys, and safe width promotions like `std::size_t(rows)` are fine), loosely-shaped parameter bags, and silent fallbacks that mask unclear invariants. Never stash temporary stack pointers on `this` for callbacks to read secretly — pass a plain typed context struct.
6. **Canonical layer & helper reuse (Rule of Two):** Keep logic in the layer that owns the concept; never leak family logic into shared paths. Code used by 1 model lives inside `src/models/<family>/`; once 2+ models need it, promote ONE verified copy to `src/core/`, `src/kernels/common/`, `src/lora/`, `src/edit/`, `src/nn/`, or `src/models/common/` and delete both duplicates.
7. **Atomic plan-then-commit updates & convergent mutators:** Never mutate live engine/session/tier state across a sequence of fallible calls patched with hand-rolled `catch (...)` rollback. Build a typed plan, stage newly allocated deltas locally, and commit inside a `noexcept` swap/move step. Memory and residency mutators must be **bidirectional and convergent** (e.g., elastic VMM KV grow shrinking and regrowing `moe-cache` slots cleanly) — never one-way `shrink_X()` mutators.

---

## 2. Architecture & Layer Boundaries

**Acyclic dependency graph in `src/`:**

```text
core/ -> kernels/ -> lora/ -> nn/ -> models/{common,<family>}/ -> engine/ -> serve/ -> cli/
  |         |                                ^                      ^          ^
  +-> weights/, gpu/, edit/ -----------------+                      |          |
  +-> tier/ --------------------------------------------------------+          |
  +-> text/, image/ -----------------------------------------------------------+
```

- **Strict layer boundaries:**
  1. `core/` — OS abstraction (`os.h` + `os/{fs,mem,proc,term}.cpp`), `Bump`, `layout`, `math`, `parse`, `gguf`, `safetensors`, `checkpoint`, `log`, `perf`, and CUDA RAII (`cuda_check.h`, `stream.h`, `heap`, `arena`, `memory`, `graph`, `uploader` [`cuda::Uploader`]). Zero ML or model concepts.
  2. `kernels/` — Hand-tuned CUDA/PTX primitives under `common/`, `attn/`, `blas/`, `control/`, `dense/`, `gdn/`, `head/`, `moe/`, `norm/`, and `rope/`. Never includes `lora/`, `nn/`, `models/`, `text/`, `engine/`, `serve/`, or `cli/`.
  3. `lora/` — Model-agnostic LoRA/DoRA/Kronecker/LoHa key parsing, stacking, and GPU weight folding (`keys.cpp`, `stack.cpp`, `fold.cu`). Never includes `nn/` or `models/`.
  4. `nn/` — Model-agnostic PyTorch-style building blocks. **One primitive per file pair**: `tensor.h`, `ctx.h`, `norm.{h,cpp}`, `linear.{h,cpp}`, `mlp.{h,cpp}`, `embedding.{h,cpp}`, `attn.{h,cpp}`, `moe.{h,cpp}`, `head.{h,cpp}`. Never dump primitives into a kitchen-sink `nn.cpp`. Keep headers NVCC-free, trivially copyable, and zero-`virtual` with `static_assert(!std::is_polymorphic_v<...>)`.
  5. `edit/` — Activation ablation & steering parser (`parse.cpp`, CPU-only) and GPU uploader (`upload.cpp`). Model-agnostic.
  6. `models/`:
     - `models/common/` — Shared, 100% model-agnostic runtime (`model.h`, `registry.{h,cpp}`, header-only `graph.h` / `stage.h` / `head_policy.h` / `probe_helpers.h` / `spec_helpers.h` / `weight_helpers.h`, `dflash2*`, `logprob_{capture,math}.{h,cpp}`, `nvfp4_reorder.{h,cpp}`, `qcache.{h,cpp}`, `suffix.{h,cpp}`, `vision.{h,cpp}`, `vision_kernels.cuh`). **Only `models/common/registry.cpp` includes `models/<family>/` headers.**
     - `models/<family>/` — One self-contained folder per LLM family (`models/inkling2/`, `models/qwen4/`, `models/deepseek/`). **All** family-only `.cu`/`.cuh` kernels live inside `models/<family>/kernels/` (enforced by `scripts/perf_lint.py` `family-kernel-dir`); an optional NVCC-free `kernels.h` stays at family root. Every family uses the **Canonical `src/models/<family>/` File Map** (omit unused optional slots; drifted synonyms blocked by `scripts/style_scan.py` `canonical_filename`):

       | Canonical Slot | Purpose & CMake Target |
       | :--- | :--- |
       | `<family>.{h,cpp}` | Public `ModelRuntime` factory & lifecycle (CUDA) |
       | `arch.h` | Architecture constants & config structs (`_host`) |
       | `internal.h` | Private runtime/state header shared across family TUs |
       | `probe.{h,cpp}` | Checkpoint / config probe (`_host`, CPU-only) |
       | `prompt.{h,cpp}` | Chat / prompt formatter (`_host`, CPU-only) |
       | `names.{h,cpp}` | Tensor key / alias mapper (`_host`, CPU-only) |
       | `load.{h,cpp}` + `load_host.{h,cpp}` | Weight loading (CUDA `load.{h,cpp}` + optional CPU-only `load_host.{h,cpp}` in `_host`) |
       | `state.{h,cpp}` | KV / recurrent / VMM pool, `init_batch_pool`, `pack_pages`, `copy_slot` |
       | `forward.{h,cpp}` **or** `decode.cpp` + `prefill.cpp` | Forward pass (one `forward.cpp` by default; `decode.cpp` + `prefill.cpp` when phases are cleanly separate) |
       | `batch.cpp`, `spec.cpp`, `vision.{h,cpp}` | Optional batched decode (`C > 1`), speculative drafter wiring, vision encoder |
       | `<feature>.{h,cpp}` + `<feature>_host.{h,cpp}` | Family-unique blocks (single-word; `_host` split only for CPU-tested boundaries, e.g., `ple`, `mtp`, `dspark`, `engram` + `engram_host`) |
       | `kernels/` | **All** family-only `.cu`/`.cuh` kernels (`ops.cu`, `slots.cu`, `vision/`, `draft/`; zero `.cu`/`.cuh` outside `kernels/`) |
  7. `weights/`, `gpu/`, `tier/`, `text/`, `image/` — Focused seam & utility libraries (`seppia_weights`, `seppia_gpu_{host,cuda}`, `seppia_tier_{host,cuda}`, `seppia_text`, `seppia_image`). `text/` never includes model families or hardcodes family special token strings.
  8. `engine/`, `serve/`, `cli/` — Session scheduling, prefix reuse, OpenAI-compatible HTTP/SSE serving, and CLI commands. **Zero `argc`/`argv` parsing outside `src/cli/`.**
- **Explicit CMake targets:** List sources explicitly in [CMakeLists.txt](../CMakeLists.txt) for `seppia_core_{host,cuda}`, `seppia_edit_{host,}`, `seppia_lora_{host,}`, `seppia_kernels_{common,attn,gdn,head,norm,rope}`, `seppia_nn`, `seppia_models_common{_host,}`, and every model target (`seppia_model_{inkling2,qwen4,deepseek}{_host,}`). Zero `GLOB` or `GLOB_RECURSE` on `src/nn/`, `src/lora/`, `src/edit/`, or `src/models/`.
- **Rewrite, never wrap:** When `nn::Ctx`, `nn::Linear`, `nn::Mlp`, `cuda::Arena`, `cuda::Heap`, or `models/common/` replaces manual scratch structs or raw CUDA handles, delete the legacy allocator, buffers, and shims in the same change. Never pass a fake 0-byte `nn::Ctx::over(ptr, 0, stream)`.
- **Single-source-of-truth scratch sizing:** Size every scratch arena through `nn::Ctx::measure()` and execute through `nn::Ctx::over(ptr, bytes, stream)` with scoped `c.scope()` LIFO lifetimes.
- **Complete cache keys:** Every topology, precision, pointer, stride, LoRA/edit hash, and device property that affects output MUST be a member of the owning cache key (`model::GraphCache`, `kernels::blas` plan cache, `tier::Fingerprint`, `weights::Policy::hash`) — zero `memcmp` on padded structs.
- **One forward loop + one graph cache per model family:** Never duplicate the transformer forward loop or maintain separate `GraphCache` instances per execution mode (linear decode, wide verify, batch verify, drafter mega-graph). Every model family MUST emit all decode/verify/batch/mega steps through a single unified `forward_step()` backed by a single `step_graphs_` cache keyed by a complete `StepGraphKey` (bucket rows, head kind, step mode, flags).

---

## 3. Structs, Headers, Portability & Control Flow

- **Flat, data-oriented structs.** Prefer plain value structs (`gpu::Facts`, `layout::Slot`, `weights::Dense`, `weights::Expert`, `Bump`, `nn::Tensor<T>`, `nn::RmsNorm<ActT, WeightT>`) over class hierarchies. Zero virtual dispatch or RTTI on inference hot paths.
- **Keep `.h` NVCC-free.** Put host interfaces in `.h` compiled by `g++`, `clang++`, or `cl` (never `#include <cuda_runtime.h>` in `include/seppia/*.h`; pass opaque `seppia::Stream`), and `__device__`/PTX templates strictly in `.cuh` included only by `.cu`.
- **Windows MSVC `/W4` and CUDA 12.8 portability.** Keep designated initializers in strict declaration order, avoid unused parameters, use explicit `int` and `std::size_t` conversions without narrowing, and never capture `constexpr` locals inside nested generic lambdas (`msvc-nested-lambda-capture` enforced by `scripts/perf_lint.py`).
- **Explicit bounds everywhere.** Every arena, slab, cache, KV tier, and loop carries an explicit byte or count bound (`Bump::limit`, `budget_bytes`, `max_ctx_tokens`, `k_max_*`). Zero unbounded host or VRAM allocations inside decode or prefill loops.
- **Short functions (~60 lines max).** Split by execution phase (`validate -> plan -> launch`), not arbitrary one-line wrappers.
- **Runtime hardware dispatch, device-only ISA guards.** Select kernels, tiles, grids, and precision at runtime from `gpu::Facts`. Never `#ifdef` or `if (sms >= ...)` / `if (cc == ...)` per GPU model in host code. `#if __CUDA_ARCH__ >= 890` and `#if defined(__CUDA_ARCH_FEAT_SM120_ALL)` are allowed only inside low-level `.cu`/`.cuh` PTX leaves.

---

## 4. Naming, Types & Units (Zero Stutter)

- **Namespace = noun, function = 1–2 word verb.** Never repeat the module or type name, never use vague verbs (`put`, `place`, `do_work`), and never write opaque booleans (`fast_lagged`).
- **Avoid `std::` and C collisions.** Keep 1-word verbs as methods (`heap.trim()`, `graph.launch()`) or sub-namespace-qualified calls (`layout::pack_slots()`, `kv::visit_bytes()`, `gpu::pick()`, `tier::make()`). Never put bare `move`, `swap`, `copy`, `open`, `close`, or `free` in root namespace. `extern "C"` ABI symbols keep the flat `seppia_*` prefix.
- **Units last, descending significance (`TIGER_STYLE`).** Attach `_bytes`, `_s`, `_ms`, `_rows`, `_elems`, `_px`, `_tokens`, or `_tok_s` when units are non-obvious, with qualifiers before the unit (`vram_max_bytes`, `step_ms`, `stride_bytes`, `workspace_bytes`, `max_ctx_tokens`).
- **Signed dims, 64-bit byte math.** Use `int` for tensor dimensions, sequence positions, and loop indices. Promote to `std::size_t` before multiplying for byte offsets (`std::size_t(rows) * cols * sizeof(T)`) to prevent 32-bit overflow on 512K-context KV caches or padded vocab tables.
- **Casing:** `PascalCase` types/enums/aliases, `snake_case` functions/variables/enum values, `member_` trailing underscore for private fields, `k_snake_case` for `constexpr` constants, `is_`/`has_` for booleans, `supports_*` for capability predicates.
- **Single-Word Sibling Law:** Inside `src/models/<family>/`, the main entry carries the family name (`<family>.{h,cpp}`); every sibling file drops the prefix and stays a crisp single word (`load.cpp`, `state.cpp`, `batch.cpp`, `forward.cpp`, `prompt.cpp`, `names.cpp`; and `reactor.{h,cpp}`, `history.{h,cpp}` in `src/serve/`). Compound `foo_bar.{h,cpp}` is permitted **only** for a hard CUDA-free `_host` CMake target boundary (`<slot>_host.{h,cpp}`, `mtp_window.h`) or until a subsystem reaches graduation into a zero-stutter subfolder.
- **Cryptic-Abbreviation Ban (Review Rule):** Outside standard 1-letter loop/tensor indices (`i, j, k, m, n, r, c, h, l, b, t, d, q, v, s, p, x, y, w`), math constants (`pi`), and CUDA thread/warp coords (`tid, wid, bid, lane, cta, warp`), ban vowel-stripped or opaque host locals (`di`, `si`, `sid`, `cnt`, `p_cnts`, `src_t`, `dst_t`, `n_dec`, `rem_gen`, `rem_ctx`). Use crisp nouns with units (`slot_id`, `draft_count`, `active_slots`, `remaining_tokens`).

```cpp
// BAD
bool fast_lagged = false;
Placement place(std::span<const Slot> slots);
void ResidencyManagerEnsureVramBudget(size_t s);

// GOOD
bool reuse_kv_stats = false;
layout::Placement layout::pack_slots(std::span<const layout::Slot> slots, std::size_t align_bytes = 256);
void tier::evict_to_fit(std::size_t need_bytes);
```

---

## 5. CUDA & Hot-Loop Discipline

- **RAII owns every GPU resource.** Use `cuda::Heap`, `cuda::Arena`, `Bump`, `cuda::DeviceBuffer`, `cuda::PinnedHost`, `cuda::MappedHost`, `cuda::OwnedStream`, `cuda::Event`, `cuda::Graph`, `cuda::Uploader`, or local RAII cuBLASLt descriptor guards with deleted copy and explicit move (`noexcept` teardown). No paired raw `cudaMalloc` / `cudaFree` in engine or kernel code.
- **Zero stalls, pageable copies, or allocations in hot loops.** Never call `cudaDeviceSynchronize`, `cudaMalloc`, `cudaFree`, `std::vector` reallocations, pageable `cudaMemcpyAsync`, `std::map` lookups, or uncached `cublasLtMatmulAlgoGetHeuristic` per decode step or prefill visit. Pass non-owning views (`nn::Tensor<T>`, `std::span<const T>`, or raw pointers + counts).
- **Zero mutable static `__device__` mailboxes.** Pass caller-owned `cuda::Arena` workspace pointers into kernels instead of global `__device__` scratch arrays.
- **Cache cuBLASLt plans in `kernels::blas`.** Route GEMMs through `kernels::blas::gemm` rather than re-running heuristics per call.
- **Check every CUDA call and kernel launch.** Wrap CUDA runtime APIs in `CUDA_CHECK(...)` and cuBLASLt calls in `kernels::blas::check(...)`. After `<<<...>>>` launches, call `CUDA_CHECK(cudaGetLastError())` — async, zero sync, immediate launch validation.
- **Cold-Path Primitives Over Inline Linter Pragmas.** `scripts/perf_lint.py --strict` enforces every rule strictly across `src/` and `include/` with zero baseline file and zero file-level exemptions. Never sprinkle `// perf-lint-ok:` or `// NOLINT` tags for routine cold-path operations. Route them through explicit semantic helpers in `src/core/`:
  - **One-time env reads:** `seppia::env::{str, integer, integer_or, floating, floating_or, flag}` in `src/core/os.h`.
  - **Cold-path `Stream` drains:** `cuda::sync_download(Stream)`, `cuda::sync_setup(Stream)`, and `noexcept` `cuda::drain_teardown(Stream)` in `src/core/cuda_check.h`.
  - **Cold-path `Event` drains:** `cuda::sync_download(const Event&)`, `cuda::sync_stage(const Event&)`, `cuda::sync_setup(const Event&)`, `cuda::sync_diagnostic(const Event&)`, and `noexcept` `cuda::drain_teardown(const Event&)` in `src/core/stream.h`.
  - **Bounded host and device allocations:** `cuda::Arena` + `Bump` or `nn::Ctx` for device scratch, and `cuda::try_pin()` / `cuda::try_map()` after explicit `os::ram_available_bytes()` / `os::has_ram_headroom()` checks in `src/core/memory.h`.
  - **Irreducible raw barriers only:** Reserve inline `// perf-lint-ok: <reason>` strictly for genuinely irreducible `cudaDeviceSynchronize()` barriers — currently only cold VMM teardown before `cuMemUnmap` in `src/core/heap.cpp:373`.
- **Zero silent fallbacks.** Every degraded path must emit one structured `[seppia:perf]` or `perf::state().note(...)` entry stating reason and impact, latched per request or via `std::call_once`.
- **Device kernel hygiene & zero hot spills:** Mark non-aliasing pointers `__restrict__`, pass tile/head dims as `template <int ...>` constants, vectorize loads (`float4`, `uint4`), never use STL containers on device, and verify `python3 scripts/check_spills.py <build_dir> --strict-hot` reports `0` hot spills across `sm_86`/`sm_89`/`sm_120`/`sm_120a` on both CUDA `12.8` and `13.4`. Do not merge distinct hot `__global__` kernels with different tile shapes or MMA atoms into unreadable `if constexpr` mega-templates.

---

## 6. Safety, Assertions, Concurrency, Tests & Hardware Proof Gates

- **Three-tier assertions:**
  1. **Compile-time (`static_assert`):** Struct sizes, alignments, trivial copyability, non-polymorphism, tile divisibility, and warp counts on host and device.
  2. **Host boundaries (always on, `SEPPIA_CHECK` / throw):** Check non-null pointers, positive dims, alignment, file bounds, and non-overlapping workspaces before kernel launch — never rely on `assert()`, which compiles out under `-DNDEBUG`.
  3. **Device hot loops:** Zero runtime `assert()` in Release `__global__`/`__device__` kernels because it injects `__assertfail` branches and register spills. Gate device invariant traps strictly behind `#ifndef NDEBUG`.
- **Error propagation & thread safety:** Throw `std::runtime_error`, `std::invalid_argument`, `std::out_of_range`, or `std::logic_error` on errors; never throw from destructors (`noexcept`) or across `extern "C"`. Wrap every `std::thread` body in `try/catch` (`std::exception_ptr`) so `SEPPIA_CHECK` never triggers `std::terminate()`. Verify shared mutable state under `cmake --workflow --preset cpu-tsan` (`5×` `test_concurrency` loops, `0` reports) and `cpu-asan`.
- **Test oracle & production-code discipline:**
  - Tests drive **real production code** (zero toy simulators). Never ship host test oracles in `src/` — keep them in `tests/`.
  - Derive numeric tolerances strictly from measured FP64/FP32 oracles (never loosen bars to pass), prove every new test once by breaking the code it guards, and never use wall-clock `sleep()` to synchronize threads.
  - **Mandatory general regression test for every bug:** Every fix must ship a permanent, general regression test covering the full failure class (fails before fix, passes after, `0` silent skips in `-L cpu` on Linux and Windows).
- **Mandatory hardware proof gates (no optimization, memory policy, or kernel ships unverified):**
  - **Eager vs. CUDA Graph bit-identity & logit parity:** Any GEMM, norm, attention, MoE, GDN, or graph change must pass `test_model_decode_graph` (bit-identical eager vs graphed decode) and `seppia validate --compare-logits` (`top1 = 1.0`, `KL = 0` for lossless algebraic/schedule refactors).
  - **Multi-warp sanitizers & spills:** Every new or modified multi-warp CUDA kernel must be covered by `python3 scripts/check_cuda_sanitizers.py <build_dir>` (`0` `memcheck`/`synccheck`/`racecheck` hazards) and pass `python3 scripts/check_spills.py <build_dir> --strict-hot` (`0` hot spills across `sm_86`/`sm_89`/`sm_120`/`sm_120a` on CUDA `12.8` and `13.4`).
  - **Host RAM, SSD writes & VRAM leaks:** Any loader, PLE, KV tier, mmap, or VRAM/RAM planner change must pass `python3 scripts/profile_mem.py --repeat 2` (including `--max-vram-leak-mb 0`, `--warm-max-write-mb`, and `--ram-cap` / `--vram-leave-mib` with `vram_balloon`) without regressing 16–32 GB VRAM / 32–64 GB RAM machines.
  - **Target-Silicon empirical proof:** Measure Before vs After `seppia bench` / `test_kernels_*` on the exact target GPU (`sm_86`/`sm_89`/`sm_120a`) before merging.

---

## 7. Comments & Pre-Merge Unslop

- **Zero explanatory prose comments.** Code must be self-documenting via crisp names and types. Delete every comment that narrates C++, explains obvious behavior, draws section banners, or drifts from code.
- **Keep ONLY rare, verified non-obvious invariants (1–2 lines, verified against the code below):**
  1. **Hardware, PTX, MMA, SMEM-swizzle, compiler-spill, or concurrency invariants** stating what breaks if removed.
  2. **Irreducible raw barrier guards:** `// perf-lint-ok: <reason>` strictly for genuinely irreducible `cudaDeviceSynchronize()` barriers (currently only cold VMM teardown in `src/core/heap.cpp:373`).
- **Pre-merge unslop gates:** Run `python3 scripts/style_scan.py . --include-tests --strict`, `python3 scripts/perf_lint.py --strict`, and `python3 scripts/check_spills.py <build_dir> --strict-hot`. Verify zero dead/zero-caller files (`git grep`), clean git tree, and net `-LOC` where possible.

---

## 8. Windows & Host Memory Invariants

1. **OS Quarantine (`src/core/os.h` + `src/core/os/` only):** Zero `#ifdef _WIN32` outside `src/core/os*`. Route file writes (`os::open_file_write`, `os::sync_file`, `os::atomic_replace`), memory-mapped / direct I/O (`os::MappedFile`, `os::DirectWriter`, `os::AsyncPrefaulter`), and host memory queries (`os::host_mem_info`, `os::ram_available_bytes`, `os::ram_total_bytes`) through `src/core/os.h`.
2. **Commit-Charge & Cgroup Awareness:** Bound host allocations and KV host-RAM parking budgets through `os::host_mem_info()` / `os::has_ram_headroom()`, respecting Linux cgroup v1/v2 `memory.max` (`clamp_cgroup_mem`) and Windows pagefile commit limits (`Pagefile`) so allocations fail gracefully before OOM-kill.
3. **Budget-Checked Pinning & Zero Pin Retry Storms:** Route pinned/mapped host allocations through `cuda::try_pin()` / `cuda::try_map()` with explicit headroom checks; latch fallback to pageable/unpinned memory once and emit `perf::state().note(...)` rather than retrying `cudaHostRegister` per tensor.
4. **Unicode-Safe & Atomic File I/O:** Never call narrow `std::fopen(..., "wb")`, narrow `std::ofstream(path.string())`, or bare `std::filesystem::rename` on cache/index/checkpoint outputs. Always use `os::open_file_write()`, `os::sync_file()`, and `os::atomic_replace()`.
