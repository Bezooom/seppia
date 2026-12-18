# Seppia · Architecture & Design

**Seppia** is a standalone, zero-Python C++20/CUDA inference engine for **Qwen4-35B-A3B** and **Inkling-2-Mini** (and drop-in fine-tunes such as **Caveling-2-Mini**), single-stream, engineered to hit hardware ceilings on 12–32 GB NVIDIA GPUs (**RTX 3090 `sm_86`**, **RTX 4090 `sm_89`**, **RTX 5090 `sm_120a`**).

It loads both **Hugging Face Safetensors** directories and **community GGUF v3** files (`seppia serve MODEL`), serves an OpenAI-compatible HTTP/SSE API with a built-in sepia chat UI and live stats (`GET /`, `GET /v1/stats`), and enforces [docs/CODING_STYLE.md](docs/CODING_STYLE.md). Public symbols live under `seppia` with 1:1 noun sub-namespaces (`seppia::kv`, `seppia::weights`, `seppia::gpu`, `seppia::tier`, `seppia::draft`, `seppia::edit`, `seppia::lora`, `seppia::nn`, `seppia::models`) matching [docs/MODULES.md](docs/MODULES.md).

---

## 1. What Seppia Is

- **Models:**
  - **`qwen4` (`Qwen4-35B-A3B`):** 40-layer hybrid architecture combining Gated DeltaNet (`src/kernels/gdn/`) and GQA+QSA sparse full-attention layers (`src/kernels/attn/gqa_*.cu`, `qsa_indexer.cu`), 256 MoE experts top-8 (`src/kernels/moe/cache.cu` per-expert GPU LRU slot cache for 12–16 GiB VRAM), 0-GiB host-RAM `mmap` PLE n-gram table (`src/models/qwen4/ple.{h,cpp}`), native `blk.40` MTP (`src/models/qwen4/mtp.{h,cpp}`), `DFlash2` drafter (`src/models/common/dflash2.{h,cpp}`), and CUDA W4A8 vision.
  - **`inkling2_loop` (`Inkling-2-Mini`):** 24 physical layers (`arch::k_layers`) executed as 48 logical visits (`0..5`, `[6, 18)` × 3 passes with cross-pass message gates, `18..23`), `arch::k_hidden = 2304`, 24 Q heads / 8 KV heads × `D = 128` (GQA 3:1), no RoPE (relative bias `d_rel = 16`, `rel_extent = 1024`, log scaling on full layers), 8 full-attention visits (`l ∈ {5, 11, 17, 23}`) + 40 sliding-window visits (`window = 1024`), 128 MoE experts top-8 (`arch::k_inter = 1152`), unpadded vocab `200,058` (`201,024` padded rows), optional DSpark 3-layer drafter (`max_tokens = 7`), optional 23-layer ViT vision tower (`40×40` px/token).
- **Workload:** single active stream + bounded FIFO queue; up to **1,048,576+ tokens** on one 24 GiB card with `seal2` SealKV (`bf16`/`fp8`/`int8`/`seal*` on Qwen4; all 12 formats including `k8v4` on Inkling-2-Mini), speculative decoding (`DFlash2` / Native MTP / `DSpark`), and host-RAM / NVMe conversation parking.
- **Design philosophy:** concrete everywhere except **six clean, NVCC-free seams** (`include/seppia/{gpu,kv,tier,draft,weights,edit}.h`, with kernel-safe POD splits `gpu_facts.h`, `edit_visit.h`, and host-only `weights_policy.h`) and one public runtime boundary (`include/seppia/engine.h`).

---

## 2. Module Map & Dependency DAG

Calls go strictly downward with explicit static library targets in `CMakeLists.txt` (pure-host CUDA API wrappers compile as `.cpp` inside `*_cuda` targets, keeping CPU-only `*_host` targets CUDA-free). See [docs/MODULES.md](docs/MODULES.md) for the exact per-file table.

- `src/cli` (`serve | warmup | suffix-build | bench | ppl | validate | doctor`) -> `src/serve` + `src/text` + `src/image` + `seppia_engine_cuda` (`seppia_serve` links `seppia_engine_host`, `seppia_text`, and `seppia_image`, never CUDA)
- `src/engine/{live.cpp,validate.{h,cpp}}` (`seppia_engine_cuda`) -> `seppia_engine_host` (`fake`, `options`, `scheduler`, `session`) + `seppia_edit` + `seppia_tier_cuda` + `seppia_gpu_cuda` + `src/models/common` + `src/models/{inkling2,qwen4}`
- `src/models/{inkling2,qwen4}` -> `src/models/common` + `src/lora` + `src/nn` + `src/kernels/*`
- `src/edit` (`parse.cpp`, `upload.cpp`) -> `seppia_core_host` / `seppia_core_cuda`
- `src/lora` (`keys.cpp`, `stack.cpp`, `fold.cu`) -> `seppia_kernels_blas` + `seppia_kernels_common` + `seppia_core_cuda`
- `src/nn` (`ctx`, `tensor`, `norm`, `linear`, `mlp`, `embedding`, `attn`, `moe`, `head`) -> `src/kernels/*` + `seppia_core_cuda`
- `src/kernels/{attn,dense,gdn,moe,control,head,norm,rope}` -> `src/kernels/common` (`STATIC`, `l2.cu` + `.cuh` headers) -> `seppia_core_cuda` -> `seppia_core_host` (leaf; zero `include/seppia/` deps in `perf.h`)
- `src/kernels/blas` (`STATIC`, cached cuBLASLt `blas.{h,cpp}`) is linked by `seppia_lora` and `seppia_nn` (and transitively by model runtimes).

---

## 3. Life of a Request

1. **HTTP / CLI (`src/serve/`):** `POST /v1/chat/completions` validates OpenAI JSON, decodes any base64 `data:` images (`src/image/`), renders Jinja template via `ChatFormat` (4-entry incremental render cache; loads tokenizer from `tokenizer.json` or embedded GGUF `tokenizer.ggml.*` metadata), replaces `<|unused_200054|>` with negative content-hash image token IDs, and **moves** `prompt_ids` into a `Job`.
2. **Scheduler (`src/engine/scheduler.{h,cpp}`):** Enqueues `Job` into bounded FIFO (`active + waiting <= 1 + max_queue`, else HTTP `503 Retry-After: 1`). Single worker thread passes a `CancelToken` into `Engine::generate()` so client disconnect or shutdown cancels mid-prefill as well as mid-decode.
3. **Prefix Reuse & KV Tiering (`src/engine/session.cpp` + `src/tier/`):**
   - Priority order: (a) `ReuseMode::parked` (strictly longer match `>= min_park_tokens` in `tier::Store` -> park live, restore best; if `restore()` returns `false` due to tight-budget LRU eviction, fall back cleanly to reset + prefill), (b) `ReuseMode::extend` (live state is strict prefix), (c) `ReuseMode::checkpoint` (last post-prefill device checkpoint is prefix), (d) `ReuseMode::none` (park live, reset).
4. **Chunked Prefill (`src/models/inkling2/prefill.cpp`, `src/models/qwen4/forward.cpp`):** Processes remaining suffix in `prefill_chunk_tokens` slices (shrinking/aligning chunk boundaries so no `PromptImage` straddles two chunks), checking `cancel.is_requested()` between chunks. Encodes images entering the chunk (`VisionEncoder::encode`, transient VRAM released after chunk), overwrites `B0` rows, runs 48 visits (`kernels::dense::dequant_rows()` for non-BF16 dense weights, `kernels::moe::wgemm()` for routed experts, `kernels::attn::prefill_lb()` for low-bit KV or `kernels::attn::prefill()` for BF16/FP8 KV), writes KV caches + optional drafter taps (sanitizing negative image token IDs before `Drafter::note_prompt()`), saves device checkpoint and last logits.
5. **Decode / Speculative Loop (`src/models/common/graph.h`, `src/models/inkling2/{decode,spec}.cpp`, `src/models/qwen4/{forward,spec}.cpp`):**
   - **Plain (`draft::Kind::none`):** Pipelined width-1 `cuda::Graph` double-buffered in `cuda::MappedHost`.
   - **Speculative (`dspark` / `suffix` / `hybrid`):** Width `{2, 4, 8}` `cuda::Graph`s with history + optional taps (`has_taps()`), fetching fixed-address buffers up front via `Drafter::proposal_buffers()`. Captures CUDA 12.8 conditional `SWITCH` verify/accept graphs when `facts.has_graph_conditionals && paths.gates_router != GatesRouterPath::coop_grid` (falling back cleanly to per-width replay + `[seppia:perf]` note otherwise). Under `draft::Mode::greedy_only`, `temperature == 0` accepts argmax matches directly while `temperature > 0` executes exact point-mass rejection (`q(d_i) = 1`, accept w.p. `p(d_i)`, resample from renormalized `p \ {d_i}`) or falls back to plain decode. `Drafter::advance()` keeps verified tokens on GPU via `verified_tokens_dev`; on the terminal round (EOS, `max_new_tokens`, `ctx_limit`, `cancel`, or `on_tokens() == false`), `Drafter::finish_round()` commits accepted draft tokens + latches the final pending tap without proposing so `ReuseMode::extend` and `tier::Store::park()` stay bit-exact. One host sync per round; zero heap allocs and zero pageable copies in the loop.
6. **Streaming Response (`src/serve/`):** Emitted tokens feed `StreamParser::feed(tok, deltas)` (O(1) pending-UTF-8 byte buffer) and stream SSE chunks (with optional OpenAI `logprobs` / `top_logprobs` via `src/models/common/logprob_{capture,math}.{h,cpp}`), updating worker-cached `LiveStats` for `GET /v1/stats` and emitting one `[seppia:perf]` line.

---

## 4. Memory Map

All engine-lifetime and decode-lifetime memory is allocated at start-up. **Zero allocations inside the decode loop.**

| Region | Owner | Backing Primitive | Lifetime | Notes |
|---|---|---|---|---|
| LLM Weights (`wproj`, `wo`, `experts`, `unembed`, norms, gates, router) | `model::Weights` | `cuda::Heap` (VMM, queried granularity) | Engine | Single VA range; sliced `unembed` quantization (72 MiB staging); `--embed-host` reads 883 MiB directly into `cuda::MappedHost` (no double copy) |
| Full-attention KV caches (`k[8]`, `v[8]`, optional `aux[8]`) + 40 sliding rings + 48 conv states | `model::State` | `cuda::Heap` (VMM, `cuMemGetAllocationGranularity(MINIMUM)`) | Engine | Reserves fixed VMM VA range for `cap_tokens` BEFORE graph capture so device pointers never relocate; physical chunks map up to fitted `max_ctx_tokens` from `gpu::fit_ctx()`; KV `cp.async` lookahead predicates `blk + 1 < num_blocks` so prefetch never faults on unmapped tail pages |
| Decode width buffers (`M ∈ {1, 2, 4, 8}`) + kernel workspaces | `model::Workspace` | `cuda::Arena` (`layout::pack_slots`) | Engine | Replaces 120+ individual `cudaMalloc`s and all ~2.4 MB of static `__device__` mailboxes. Splits transient `scratch_bytes` (phase-packed) from persistent zero-initialized CTA `counter_bytes` (non-aliasing `[0, inf)` lifetime, zeroed at startup + session reset/error) |
| Prefill scratch + prompt device checkpoint + drafter commit scratch | `model::Workspace` | `cuda::Heap` + `cuda::Arena` | Engine | Explicit disjoint borrow slices with host liveness/overlap assertions (reuses ~336 MB idle prefill region safely) |
| DSpark Drafter weights & context rings | `draft::Dspark` | `cuda::Heap` + `cuda::MappedHost` | Engine | Constructed via `draft::make(..., profile.ctx.tokens)` **before** `gpu::fit_ctx()` so drafter VRAM is excluded from `free_vram_bytes`; shares `embed`/`embed_norm`/`unembed` via `draft::SharedWeights`; preallocated pinned staging for `note_prompt()` |
| Activation edits (ablation + steering) | `edit::Plan` | Single packed 16B-aligned `cuda::DeviceBuffer` | Engine | Zero VRAM when inactive; move-clearing RAII; every vector after `ablation_params` aligned to 16 B for `float4` |
| Vision tower weights + per-image workspace | `model::VisionEncoder` | `cuda::Heap` (609 MiB) + transient `cuda::DeviceBuffer` | Engine / per-image | Transient scratch (up to 850 MiB) allocated per image and released on return via `cuda::DeviceBuffer` RAII |
| Parked conversations (host RAM + optional NVMe disk) | `tier::Store` | `cuda::PinnedHost` (2 MiB hugepages) + optional NVMe files | Engine / persistent | Per-entry `cuda::Event` fence (`cudaStreamWaitEvent` on `restore()`, host sync on `restore_bytes()`/`remove()`/`clear()`/evict/spill/`~Store()`); auto host budget `min(max(2×full, min(RAM/4, 32 GiB)), RAM/2)` |
| CUDA thread stack | `model::State` | `cudaDeviceSetLimit(cudaLimitStackSize, 0)` | Engine | Called **before** `gpu::fit_ctx()` queries free VRAM (skipped in `-G` Debug builds); saves ~123 MiB idle stack reservation; Release `.cu` builds enable `--ptxas-options=--warn-on-local-memory-usage` |

---

## 5. The Six Seams

Every seam is one NVCC-free header in `include/seppia/` (with kernel-safe POD headers `gpu_facts.h`, `weights.h`, `edit_visit.h` free of `<filesystem>`/`<string>`/`<vector>`/`<memory>`). Zero registries, factories, or dynamic plugins; all choices resolve once at start-up.

### 5.1 GPU Profile (`include/seppia/{gpu_facts,gpu}.h`, `seppia::gpu`)
- **Contract:** Kernel-safe `Facts` (`std::array<char, 128> name`, `smem_block_optin_bytes`, `cuda_runtime_version`, `cuda_driver_version`, `has_fp8`, runtime-verified multi-CTA `has_clusters` [false on `sm_86`/`sm_89`/`sm_120`], `has_pdl`, `has_l2_evict_first`, `has_coop_launch`, CUDA 12.8 `has_graph_conditionals`, exact `cc == 120` + `SEPPIA_HAS_SM120A` `has_block_scaled_mma`) and `Paths` (`AttnPath`, `DenseM1Path`, `MoeDownPath`, `MoeMmaPath`, `PrefillGemmPath`, `SlidingPrefillPath`, `GatesRouterPath` defaulting to `non_coop`, `L2HintMode`, `PdlMode`); host-only `Support`, `Preset`, `CtxLimit`, `PathOverrides`, `Precision`, `Overrides`, `Profile`, `read()` (in `src/gpu/device.cpp`), pure `pick()`, `is_supported()`, `describe()`, `fit_ctx()`.
- **Support rule:** `is_supported(kv::Format, facts)` checks `!kv::spec(fmt).is_hw_fp8_required || facts.has_fp8`; `is_supported(DenseFormat/ExpertFormat, facts)` returns `true` for all formats (FP8 has software decode on `sm_86`, hardware on `sm_89+`). Adding a new KV or weight format requires **0 edits in `src/gpu/`**.
- **Serving presets:** `rtx_3090` & `rtx_4090` (24 GB): `int8` dense, `k8v4` KV on Inkling-2-Mini (Qwen4 rejects `k8v4` and resolves to `int8` by default; pass `seal4`/`seal2`/`fp8` as needed), `CtxMode::auto_fit` (cap `512,000`), `prefill_chunk_tokens = 2048`, `draft::Kind::dspark`, `is_embed_host = true`, `has_vision = false`. `rtx_5090` (32 GB): `fp8` dense, `fp8` KV, `CtxMode::fixed` (`262,144` tested default), `prefill_chunk_tokens = 3072`, `draft::Kind::dspark`, `is_embed_host = false`, `has_vision = true`. `none`: `bf16` dense, `has_fp8 ? fp8 : int8` KV, `65,536` ctx, `has_vision = true`.

### 5.2 KV Format (`include/seppia/kv.h`, `seppia::kv`)
- **Contract:** `Format`, `Spec` (`is_low_bit`, `has_rotation`, `is_hw_fp8_required`, `block_tokens`, 16B-aligned `{k,v,aux}_block_bytes`), `spec()`, `is_low_bit()`, `blocks()`, `{k,v,aux,visit,total}_bytes()`, `CacheView` (plain C arrays, block-major `[block][kv_head]`, 16B-aligned base pointers so prefix `[0, n)` is contiguous from offset 0). On `int4`/`k8v4`, `v_block_bytes = 1024` has zero per-token V scale because V is RMS-normed before FWHT rotation; on `fp4`, 128 B scales are E4M3 per group of 16.
- **Ownership rule:** **ALL attention kernels — BF16/FP8 decode (`decode_m1.cu`, `decode_tc.cu`), BF16/FP8 prefill (`prefill.cu`), low-bit KV (`decode_lb.cu`, `prefill_lb.cu`), SealKV (`decode_seal.cu`, `decode_seal_low.cu`, `prefill_seal.cu`, `seal_pack.cu`), and Qwen4 GQA+QSA (`gqa_decode.cu`, `gqa_prefill.cu`, `qsa_indexer.cu`) — live inside `src/kernels/attn/`** and dispatch through `src/kernels/attn/dispatch.cpp`.
- **Internal codec contract (`src/kernels/attn/kv_codec.cuh`):** MMA-aligned (`m16n8k16`) register interface supporting per-token scales (`int8`/`int4`), folded group-16 E4M3 scales (`fp4`), and multi-query QJL residuals (`k_aux_block_bytes > 0`) with zero per-token warp reductions:
  - `static constexpr std::size_t k_key_block_bytes, k_val_block_bytes, k_aux_block_bytes;`
  - `__device__ static void pack_k_warp(const float (&k_reg)[4], int lane, int pos_in_blk, void* k_blk, void* aux_blk);`
  - `__device__ static void pack_v_warp(const float (&v_reg)[4], int lane, int pos_in_blk, void* v_blk);`
  - `__device__ static void load_k_scales(const void* k_blk, int n_half, int lane, float& scale0, float& scale1);` (`1.0f` when group-scaled)
  - `__device__ static void load_k_frag(const void* k_blk, int n_half, int k_slice, int lane, uint32_t (&b_frag)[2]);` (folds group scales into `b_frag` when group-scaled)
  - `__device__ static void project_q_row(const float (&q_reg)[4], int lane, float (&q_proj_out)[4]);` (CTA-hoisted into SMEM `[BM, 128]` BF16 once before KV loop; no-op when `k_aux_block_bytes == 0`)
  - `__device__ static void load_aux_scales(const void* aux_blk, int n_half, int lane, float& r0, float& r1);`
  - `__device__ static void load_aux_frag(const void* aux_blk, int n_half, int k_slice, int lane, uint32_t (&b_frag)[2]);` (expands 1-bit signs to `±1.0` BF16 for `m16n8k16`, guarded by `if constexpr (Codec::k_aux_block_bytes > 0)`)
  - `__device__ static void load_v_frag(const void* v_blk, int d_slice, int k_slice, int lane, uint32_t (&b_frag)[2]);`
- **Add a new format:** Edit `include/seppia/kv.h`, add the codec/kernels in `src/kernels/attn/`, register in `src/kernels/attn/dispatch.cpp`, and add an L0 test in `tests/l0/`. **0 files outside Seam 2.**

### 5.3 KV Storage Tier (`include/seppia/tier.h`, `seppia::tier`)
- **Contract:** `Store` (`kind`, `find_prefix`, `meta` returning `std::shared_ptr<const Meta>`, `park`/`restore` taking `std::span<const ConstDeviceSpan>`/`std::span<const DeviceSpan>` with span validation, `cudaStreamWaitEvent` on `restore()`, `restore_bytes()` CPU-read event sync, and full-entry strict-prefix superseding, `park_bytes`/`restore_bytes`, `remove`, `clear`, `stats` thread-safe), `Fingerprint` (serialized field-by-field), `Settings`, `tier::make()` (returns `nullptr` if both host and disk are disabled).
- **Today:** `tier::HostRam` (`src/tier/slab.{h,cpp}` + `src/tier/{host_ram.cpp,make.cpp}`): 2 MiB hugepage pinned slab, first-fit gap allocator, LRU eviction, per-entry `cuda::Event` fence, optional `std::unique_ptr<Store> spill_tier` (`src/tier/disk.{h,cpp}`) with disjoint entry ID partitioning.

### 5.4 Drafter (`include/seppia/draft.h`, `seppia::draft`)
- **Contract:** `Kind` (`none`, `dspark`, `dflash2`, `mtp`, `suffix`, `hybrid`), `Mode` (`distribution`, `greedy_only`), `Settings`, `Proposal` (`max_tokens`, `host_count`, `logits_stride_elems` % 4 == 0, `count_dev == nullptr` => `max_tokens`, fixed-address lifetime), inline `SharedWeights`, `Drafter` (`has_taps`, `max_tokens`, `fingerprint_hash`, `proposal_buffers`, `reset`, `note_prompt`, `propose`, `advance` with `verified_tokens_dev` + `first_verified_pos` = `P+1` & `taps[i]` at `P+i`, `finish_round` for terminal speculative rounds, checkpoints), and `draft::make()` (returns `nullptr` for `Kind::none`; called before `gpu::fit_ctx()`).
- **Today:** `dflash2` (`src/models/common/dflash2.{h,cpp}`), `mtp` (`src/models/qwen4/mtp.{h,cpp}`), `draft::Dspark` (`src/models/inkling2/dspark.{h,cpp}`), `draft::SuffixIndex` (`src/models/common/suffix.{h,cpp}`), `hybrid` (neural drafter + grafted suffix tree), and `none`.

### 5.5 Weight Format & Container (`include/seppia/{weights,weights_policy}.h`, `seppia::weights`)
- **Contract:** Trivially copyable device-safe `Dense` (`group_elems = 0` for ungrouped) and `Expert` (independent `w13_format` and `w2_format`, `GateUpLayout::{interleaved, split}`), `storage_bytes(type, row_elems, rows)` enforcing per-row block divisibility, and host-side `LayerOverrides`/`Policy` (independent `wproj[24]` and `wo[24]` for mixed GGUF recipes)/`parse_overrides()`/`resolve()`/`summarize()`/`hash()` (excludes `is_embed_host`).
- **Ownership rule:**
  - **ALL dense decode GEMVs AND `dequant_rows(const weights::Dense&, void* out_bf16, Stream)` live in `src/kernels/dense/`.**
  - **ALL MoE expert kernels — decode `up`/`down` (`fp8_block` native HF block-128 FP8, NVFP4, MXFP8, K-quants, IQ4_XS), zero-VRAM `16x256` coalesced `s8tc` super-tiles (`repack.cu`, `s8tc.cu`), prefill `route`, grouped `wgemm`, AND GPU LRU slot cache (`cache.cu`) — live in `src/kernels/moe/`** (with host-side `s8tc` repacking in `src/weights/repack_moe.{h,cpp}` and shared tile layout in `src/kernels/common/s8tc_moe_layout.h`).
  - **Shared GGUF block structs & dequants** live once in `src/kernels/common/quant_blocks.cuh` (safe unaligned loads for 17B/18B/22B/34B/210B blocks).
  - **Model-agnostic containers** live in `src/core/{safetensors,gguf,checkpoint}.{h,cpp}` and `src/models/common/nvfp4_reorder.{h,cpp}`; **Inkling-2-Mini schema and key maps** live in `src/models/inkling2/names.{h,cpp}`.
- **Internal `WeightTile<Fmt>` contract (`src/kernels/dense/weight_tile.cuh`):** Block-cursor design amortizing K-quant scale headers once per super-block and hoisting `row_map` + per-row scales once per row:
  - `static constexpr int k_block_k;` (`8` for BF16, `16` for FP8/INT8, `32` for Q4_0/Q5_0/Q8_0/IQ4_NL/MXFP4, `128` for GPTQ INT4, `256` for Q4_K/Q5_K/Q6_K/IQ4_XS)
  - `static constexpr bool k_has_row_scale;` (`true` for `int8`/`fp8`, `false` for block-scaled/BF16)
  - `struct BlockState;` (unpacked block scales + base pointer)
  - `__device__ static float load_row_scale(const weights::Dense& w, int phys_row);` (`1.0f` when `!k_has_row_scale`)
  - `__device__ static BlockState load_block(const weights::Dense& w, int phys_row, int block_idx);` (caller resolves `w.row_map` once per row)
  - `__device__ static void decode8(const BlockState& st, int sub_k, uint32_t (&out_bf16x2)[4]);`
  - `__device__ static float dot8(const BlockState& st, int sub_k, const uint32_t (&x_bf16x2)[4]);`
- **GPTQ INT4 (`DenseFormat::int4`, `desc_act == false`):** `quant_override_dir` safetensors (`layers.N.attn.{wproj,wo}.{qweight,scales,qzeros}`, optional `unembed.*`), AutoGPTQ v1 `z+1` decoded at load into row-major `uint32_t[rows, cols/8]`, `half[rows, cols/128]`, optional packed 4-bit `uint8_t[rows, ceil_div(cols / 128, 2)]` (byte-only loads).
- **GGUF v3 & native NVFP4:** GGUF NVFP4 (`ggml_type = 40`, 36 B / 64 vals, `low=j, high=j+8`, split `ffn_gate_up_exps`, `<name>.scale` `f32[128]`) re-orders into bit-identical native `ExpertFormat::nvfp4` (`GateUpLayout::interleaved`); K-quant experts keep `GateUpLayout::split` with independent `w13_format`/`w2_format`. Standalone `.gguf` tokenizer loads via `src/text/` from `seppia::gguf::File`.
- **Adding INT4 GPTQ, per-layer policy, or GGUF K-quants:** **0 files outside Seam 5.**

### 5.6 Activation Edits (`include/seppia/{edit_visit,edit}.h`, `seppia::edit`)
- **Contract:** Kernel-safe `edit::Visit` (`<= 40 B`; `ablation_dir`, `ablation_detector`, `ablation_params` `[weight, offset, floor, detector_threshold]`, `steer_vec`, `steer_alpha`, `ablation`); host-only move-clearing `edit::Plan` (`kind`, `hash`, `attn[48]`, `mlp[48]`, `device_owner`), `edit::Settings`, `edit::load()`.
- **On-disk `--steer FILE` schema (safetensors):** optional `attn_vecs` (`F32`/`BF16 [48, 2304]`) + `attn_alpha` (`F32[48]`), optional `mlp_vecs` + `mlp_alpha`; effective alpha = `file_alpha[v] * steer_scale`; zero alpha leaves `steer_vec = nullptr`; all-inactive normalizes `kind = Kind::none`.
- **Ownership:** Parsing (`src/edit/parse.cpp`, `seppia_edit_host`) and GPU upload (`src/edit/upload.cpp`, `seppia_edit`) live strictly in `src/edit/`. **0 files outside Seam 6.**

---

## 6. Glossary & Testing Contract

- **Glossary:** `visit` (1 of 48 logical layer passes), `prefill`, `decode`, `propose`/`verify`/`advance`, `checkpoint`, `park`/`restore`, `quantize`/`dequantize`, `ablate`/`steer`, `preset`, `path`, `precision`, `max_ctx_tokens`.
- **Web UI embedding:** `web/index.html` is converted at build time via `${CMAKE_COMMAND} -P` (`add_custom_command` attached to `seppia_serve`'s `SOURCES`) into `${CMAKE_BINARY_DIR}/generated/serve/web_ui.h` (zero Python/xxd dependency; Ninja-parallel safe).
- **Testing tiers** (see [docs/MODULES.md](docs/MODULES.md) §4 — **41 `cpu` / 25 `l0` / 7 `l1` = 73 tests**):
  - **CPU (`ctest -L cpu`, 38 pure CPU-only + 3 CUDA-enabled):** zero CUDA in `--preset cpu-tests`, runs on Linux & Windows MSVC plus `cpu-asan` / `cpu-tsan`.
  - **L0 (`ctest -L l0`, `RESOURCE_LOCK gpu`, `SKIP_RETURN_CODE 77`):** GPU <2 GB synthetic, FP64 CPU oracles (`-fno-fast-math -ffp-contract=off` scoped to oracle TUs) + bit-lock hashes per `gpu::Precision`, plus `scripts/check_cuda_sanitizers.py`.
  - **L1 (`ctest -L l1`, 7 tests, `RESOURCE_LOCK gpu`, `SKIP_RETURN_CODE 77`):** GPU + model weights, teacher-forced parity + **eager vs CUDA-graph bit-identity** (`Options::use_cuda_graphs`).
  - **L2 (`seppia validate` & `seppia ppl`):** full-model golden KL/top-1 + greedy + long-path gap check via `src/engine/validate.{h,cpp}` and exact teacher-forced cross-entropy NLL/perplexity via `src/cli/ppl.cpp`.
  - **Static Gates (`scripts/perf_lint.py --strict`, `scripts/style_scan.py . --include-tests --strict`, `scripts/check_spills.py <build_dir> --strict-hot`):** zero baseline debt across `src/` & `include/`.
