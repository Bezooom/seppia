# Seppia · Module Map, File Names & Namespaces (Blueprint v4)

Seppia uses **1 folder = 1 static library** via `seppia_library()` (`GLOB CONFIGURE_DEPENDS`, header-only folders become `INTERFACE` targets using `INTERFACE` visibility, `*_120a.cu` filtered out of `seppia_kernels_moe` into a dedicated `CUDA_ARCHITECTURES 120a-real` / `CUDA_SEPARABLE_COMPILATION OFF` object library when CUDA Toolkit >= 12.8 and `sm_120a` is enabled; `SEPPIA_HAS_SM120A=1` is exported `PUBLIC` on `seppia_core_cuda` so both `seppia_gpu_cuda` and `seppia_kernels_moe` agree). Every `.h` file is 100% NVCC-free; `__device__`/PTX templates live strictly in `.cuh` (included only by `.cu`). Pure-host CUDA API wrappers compile as `.cpp` against `CUDA::cudart` (zero `nvcc` overhead). Calls go strictly downward — zero cycles.

---

## 1. Static-Library Dependency DAG

All CPU libraries link `seppia_core_host` (`perf.h` has zero `include/seppia/` deps; `convert.h`/`gguf.h` share header-only `weights::Storage`). `seppia_kernels_blas` (`CUDA::cublasLt`) is linked by `seppia_nn`, `seppia_model_inkling2`, and `seppia_model_qwen4` (never by `attn`, `dense`, `moe`, `gdn`, `control`, or `head`). All `*_cuda` and `seppia_kernels_*` targets link `seppia_core_cuda`.

```text
seppia (single CLI binary: src/cli)
  ├── seppia_serve (src/serve + generated web_ui.h)  [CUDA-free]
  │     ├── seppia_engine_host (src/engine: fake, options, scheduler) [CUDA-free]
  │     │     ├── seppia_gpu_host (src/gpu/profile.cpp)               [CUDA-free]
  │     │     ├── seppia_tier_host (src/tier: disk, slab)             [CUDA-free]
  │     │     ├── seppia_models_common_host          [CUDA-free: registry, qcache, nvfp4_reorder, suffix]
  │     │     ├── seppia_model_inkling2_host         [CUDA-free: name_map, edit parser]
  │     │     ├── seppia_model_qwen4_host            [CUDA-free: placement, ple]
  │     │     └── seppia_weights (src/weights)       [CUDA-free]
  │     ├── seppia_text (src/text)                   [CUDA-free]
  │     └── seppia_image (src/image)                 [CUDA-free]
  ├── seppia_text
  ├── seppia_image
  └── seppia_engine_cuda (src/engine: live, session, validate) [CUDA .cpp]
        ├── seppia_engine_host
        ├── seppia_tier_cuda (src/tier: host_ram, make)        [CUDA .cpp: hugepage DMA + event fence]
        ├── seppia_gpu_cuda (src/gpu: device, cluster_probe)   [CUDA .cpp: gpu::read() Facts; inherits SEPPIA_HAS_SM120A]
        ├── seppia_models_common (src/models/common) [explicit target: ModelRuntime, registry, GraphCache, DFlash2]
        ├── seppia_model_inkling2 (src/models/inkling2) [explicit target: Inkling-2-Mini + vision/draft kernels]
        └── seppia_model_qwen4 (src/models/qwen4)    [explicit target: Qwen4-35B-A3B + MTP + PLE + vision kernels]
              ├── seppia_model_{inkling2,qwen4}_host
              ├── seppia_models_common
              ├── seppia_nn (src/nn)                 [explicit target: Ctx, Tensor, Linear, Mlp, Norm, RoPE, Attn, MoE, Head]
              └── seppia_kernels_{attn,blas,control,dense,gdn,head,moe,norm,rope}
                    ├── seppia_kernels_common        [INTERFACE: .cuh headers only]
                    └── seppia_core_cuda             [CUDA .cpp: check, stream, heap, arena, memory, graph, uploader]
                          └── seppia_core_host       [CUDA-free leaf: zero include/seppia/ deps]
```

**CPU-only build (`SEPPIA_ENABLE_CUDA=OFF`, preset `cpu-tests`):** builds every CUDA-free library (`seppia_core_host`, `seppia_weights`, `seppia_gpu_host`, `seppia_tier_host`, `seppia_models_common_host`, `seppia_model_inkling2_host`, `seppia_model_qwen4_host`, `seppia_text`, `seppia_image`, `seppia_engine_host`, `seppia_serve`) and all `tests/cpu/*.cpp` targets with zero `#ifdef SEPPIA_ENABLE_CUDA` hacks and zero CUDA headers. Each test links ONLY the library it tests.

---

## 2. Public Headers (`include/seppia/`, 100% NVCC-Free, 1:1 Namespace Bijection)

### Kernel-Safe POD Headers (Zero `<filesystem>`, `<string>`, `<vector>`, `<memory>`)
| File | Namespace | Key Types & Verbs |
|---|---|---|
| `include/seppia/types.h` | `seppia` | `Stream`, `BasicDeviceSpan<Ptr>` (default `rows = 0`), `DeviceSpan`, `ConstDeviceSpan`, `lookup_name()`, `lookup_value()` |
| `include/seppia/model_config.h` | `seppia` | `RopeKind`, trivially copyable `ModelConfig` (runtime geometry + `inkling2_mini()` preset) |
| `include/seppia/kv.h` | `seppia::kv` | `Format`, `Spec`, `CacheView` (plain C arrays, 16B-aligned base pointers), `spec()`, `is_low_bit()`, `blocks()`, `k_bytes()`, `v_bytes()`, `aux_bytes()`, `visit_bytes()`, `total_bytes()`, `name_of()`, `parse()` |
| `include/seppia/weights.h` | `seppia::weights` | `Container`, `Storage`, `DenseFormat`, `ExpertFormat`, `GateUpLayout`, `Dense` (`group_elems = 0`), `Expert`, `storage_bytes(type, row_elems, rows)`, `name_of()`, `parse_dense()`, `parse_expert()` |
| `include/seppia/gpu_facts.h` | `seppia::gpu` | `Facts` (`std::array<char, 128> name`, exact `cc == 120` `has_block_scaled_mma`, multi-CTA `has_clusters`, CUDA 12.8 `has_graph_conditionals`), `AttnPath`, `DenseM1Path`, `MoeDownPath`, `MoeMmaPath`, `PrefillGemmPath`, `SlidingPrefillPath`, `GatesRouterPath` (default `non_coop`), `L2HintMode`, `PdlMode`, `Paths` |
| `include/seppia/edit_visit.h` | `seppia::edit` | `AblationKind`, `Visit` (`<= 40 B`, `ablation_params` `[weight, offset, floor, detector_threshold]`) |

### Host-Only Seam Headers
| File | Namespace | Key Types & Verbs |
|---|---|---|
| `include/seppia/weights_policy.h` | `seppia::weights` | `LayerOverrides` (`dense`, `wproj`, `wo`), `Policy` (`wproj[24]`, `wo[24]`, `w13_expert[24]`, `w2_expert[24]`), `parse_overrides()`, `resolve()`, `summarize()`, `hash()` |
| `include/seppia/gpu.h` | `seppia::gpu` | `Support`, `Preset`, `CtxMode`, `CtxLimit`, `PathOverrides`, `Precision`, `Overrides`, `Profile`, `read()`, `is_supported()`, `pick()`, `describe()`, `fit_ctx()`, `name_of()`, `parse()` |
| `include/seppia/edit.h` | `seppia::edit` | `Kind`, `name_of()`, `Settings`, move-clearing `Plan` (`hash`, `attn[48]`, `mlp[48]`), `load()` |
| `include/seppia/draft.h` | `seppia::draft` | `Kind`, `Mode`, `Settings`, `Proposal` (`max_tokens`, `host_count`, `logits_stride_elems` % 4 == 0, fixed-address lifetime), `SharedWeights`, `Drafter` (`proposal_buffers()`, `fingerprint_hash()`, `advance()`, `finish_round()`), `name_of()`, `parse()`, `make()` |
| `include/seppia/tier.h` | `seppia::tier` | `Kind`, `Location`, `HostMode`, `Fingerprint` (serialized field-by-field), `Entry`, `Meta`, `PrefixMatch`, `Usage`, `Stats`, `Settings`, `Store` (D2H/H2D `cuda::Event` + `cudaStreamWaitEvent` + `restore_bytes` sync + full-entry strict-prefix), `make()` |
| `include/seppia/engine.h` | `seppia` | `CancelToken`, `Sampling`, `PromptImage`, `Prompt`, `ReuseMode`, `FinishReason`, `name_of()`, `GenerateStats`, `LiveStats`, `Options`, `Engine`, `open_engine()` |

---

## 3. Source Tree (`src/`, 1 Folder = 1 Static Library, Zero Stutter)

### `src/core/` (host targets) — `seppia_core_host` (100% CUDA-free leaf, zero `include/seppia/` deps in `perf.h`)
| File | Namespace | One-Line Job |
|---|---|---|
| `check.h` | `seppia` | `SEPPIA_UNREACHABLE()`, `SEPPIA_CHECK()` host boundary invariant macros |
| `convert.h` | `seppia` | Exact `bf16_to_f32`, `f32_to_bf16`, `f16_to_f32`, `f32_to_f16` (uses unified `weights::Storage` — no duplicate `DType`) |
| `math.h` | `seppia::math` | `align_up()`, `ceil_div()`, `splitmix64()` |
| `parse.h` | `seppia::parse` | `fail()`, `ascii_lower()`, `named()`, `name_of()`, `bytes()` |
| `bump.h` | `seppia` | Dual-pass `Bump::measure()` / `over()` / `fork()` / `take_max()` |
| `layout.h`, `layout.cpp` | `seppia::layout` | `Slot`, `Placement`, `pack_slots()` greedy largest-first lifetime interval packer |
| `log.h`, `log.cpp` | `seppia::log` | Atomic single-`fwrite` structured `<word> key=value` stderr logger + `spdlog` init |
| `perf.h`, `perf.cpp` | `seppia::perf` | Zero-seam `[seppia:perf]` telemetry `Gate`/`Summary`/`State` (incl. `moe_mma` guard) + header-only NVTX3 `Range` |
| `os.h`, `os/{fs,mem,proc,term}.cpp` | `seppia::os`, `seppia::env` | `MappedFile` (RAII `mmap` + direct/cached I/O), `DirectWriter`, `AsyncPrefaulter`, cgroup v1/v2 `HostMemInfo`, `env::{str,integer,integer_or,floating,floating_or,flag}` |
| `safetensors.h`, `safetensors.cpp` | `seppia::safetensors` | Zero-copy mmap `File` + sharded `Bundle` (`index.json`) with transparent `string_view` lookup |
| `gguf.h`, `gguf.cpp` | `seppia::gguf` | Model-agnostic GGUF v3 zero-copy mmap `File` (13 KV types, alignment default 32, row-checked offsets, `ggml_type` 40 -> `nvfp4_ggml`) |
| `checkpoint.h`, `checkpoint.cpp` | `seppia::checkpoint` | Unified `Bundle` over Safetensors or GGUF exposing `find()`, `require()`, `read_bytes()`, `read_f32()` |

### `src/core/` (CUDA targets) — `seppia_core_cuda` (100% `.cpp`, zero `nvcc`, single `seppia::cuda` namespace)
| File | Namespace | One-Line Job |
|---|---|---|
| `cuda_check.h` | `seppia::cuda` | `CUDA_CHECK()`, `check()`, semantic cold-path drains `sync_download()`, `sync_setup()`, `sync_diagnostic()`, `drain_teardown()` |
| `stream.h` | `seppia::cuda` | RAII `OwnedStream` and `Event` (`cudaEventDisableTiming`) |
| `heap.h`, `heap.cpp` | `seppia::cuda` | CUDA VMM `Heap` querying `cuMemGetAllocationGranularity(MINIMUM)` + VA pre-reservation |
| `arena.h`, `arena.cpp` | `seppia::cuda` | Single-allocation `Arena` consuming `layout::pack_slots()` |
| `memory.h`, `memory.cpp` | `seppia::cuda` | RAII `DeviceBuffer`, `PinnedHost`, `MappedHost`, budget-checked `try_pin()` (stream-ordered async ops only) |
| `graph.h`, `graph.cpp` | `seppia::cuda` | RAII `Graph` + CUDA 12.8 conditional `SWITCH` node handles (`capture()`, `launch(stream)`, move-only) |
| `uploader.h`, `uploader.cpp` | `seppia::cuda` | Batched `Uploader` (2×64 MiB pinned bounce buffers + 4-thread `pread` pool for Safetensors & GGUF) |

### Seam Modules (`weights/`, `gpu/`, `tier/`)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/weights/policy.cpp` | `seppia_weights` [CPU] | `seppia::weights` | `parse_overrides()`, `resolve()`, `summarize()`, `hash()` |
| `src/gpu/profile.cpp` | `seppia_gpu_host` [CPU] | `seppia::gpu` | Pure CPU `is_supported()`, `pick()`, `describe()`, `fit_ctx()` |
| `src/gpu/device.cpp` | `seppia_gpu_cuda` [CUDA `.cpp`] | `seppia::gpu` | `gpu::read()` querying all `Facts` once at startup (exact `cc == 120` `SEPPIA_HAS_SM120A`, cluster size `>= 2`, CUDA 12.8 `SWITCH`) |
| `src/tier/{slab,disk}.{h,cpp}` | `seppia_tier_host` [CPU] | `seppia::tier` | `Slab` first-fit gap allocator, LRU eviction, prefix matching, and NVMe disk KV parking tier |
| `src/tier/{host_ram.cpp,make.cpp}` | `seppia_tier_cuda` [CUDA `.cpp`] | `seppia::tier` | `HostRam` (2 MiB hugepage pinned slab + per-entry `cuda::Event` fence + optional `spill_tier`) & `tier::make()` |


### `src/kernels/` — Pure Compute Primitives (Zero Alloc, Zero Sync, Zero Mutable `__device__` Mailboxes)
Every kernel header exposes a `Workspace` struct + CPU-callable `WorkspaceBytes { scratch_bytes, counter_bytes } workspace_bytes(const gpu::Facts&, const gpu::Paths&, ...)` so transient scratch packs with phase lifetimes while persistent zero-initialized atomic CTA counters get non-aliasing `[0, ∞)` lifetime in `layout::pack_slots()`.
| Subfolder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `common/{pdl,mma,convert,fp8x,l2,quant_blocks}.cuh` | `seppia_kernels_common` [`INTERFACE`] | `seppia::kernels` | Unified PDL (`pdl_wait_fenced`), MMA (`m16n8k16`/`ldmatrix`/`movmatrix`), BF16/INT8 converts, per-arch FP8, L2 hints, shared GGUF K-quant block decoders |
| `blas/{blas.h,blas.cpp}` | `seppia_kernels_blas` [CUDA `.cpp`] | `seppia::kernels::blas` | ONE cached cuBLASLt `Plan` cache + `gemm()` + `check()` (`CUDA::cublasLt` linked here only) |
| `attn/{attn.h,gqa_qsa.h,common.cuh,kv_codec.cuh,seal_codec.cuh,gqa_common.cuh,decode_*.cu,prefill*.cu,gqa_*.cu,qsa_indexer.cu,seal_pack.cu,dispatch.cpp}` | `seppia_kernels_attn` | `seppia::kernels::attn` | Seam 2: BF16/FP8, low-bit (`int8`/`k8v4`/`int4`/`fp4`/`tq4`/`tq3`), SealKV (`seal4`/`seal42`/`seal3`/`seal2`), and Qwen4 GQA + QSA sparse attention |
| `dense/{dense.h,weight_tile.cuh,gemv.cu,dequant.cu,mix.cu,gates.cu,router.cu,rows.cu}` | `seppia_kernels_dense` | `seppia::kernels::dense` | Seam 5: `WeightTile<Fmt>` (`BlockState` + `k_has_row_scale` + `dot8`) decode GEMV/proj/head, `dequant_rows()`, `mix` (fused ablation+steer), `gates`, `router`, `embed`, prefill row ops |
| `moe/{moe.h,cache.h,moe_device.cuh,up.cu,down.cu,route.cu,wgemm.cu,cache.cu}` (+ optional `{up,down}_120a.cu`) | `seppia_kernels_moe` | `seppia::kernels::moe` | Seam 5: decode `up`/`down`, prefill `route`, grouped `wgemm` (NVFP4/MXFP8/K-quants/IQ4_XS), and on-device GPU per-expert LRU slot cache (`cache.cu`) |
| `gdn/{gdn.h,gdn_device.cuh,conv1d.cu,norm_gated.cu,prefill.cu,recurrent.cu}` | `seppia_kernels_gdn` | `seppia::kernels::gdn` | Gated DeltaNet recurrent/prefill, causal conv1d, and sigmoid-gated RMSNorm for Qwen4 |
| `control/{control.h,ops.cu}` | `seppia_kernels_control` | `seppia::kernels::control` | Pipelined width-1 chain advance/undo, verify rollback, CUDA conditional switch ops |
| `head/{head.h,pruned_unembed.h,select.cu,radix.cu,bitmask.cu,pruned_unembed.cu}` | `seppia_kernels_head` | `seppia::kernels::head` | Vectorized `argmax`, exact Tensor Core pruned unembed, GPU grammar bitmask, top-k/top-p radix sampling, Gumbel-max |
| `norm/{norm.h,norm.cu}` | `seppia_kernels_norm` | `seppia::kernels::norm` | RMSNorm, LayerNorm, GELU, SiLU, SwiGLU, residual/bias ops |
| `rope/{rope.h,rope.cu}` | `seppia_kernels_rope` | `seppia::kernels::rope` | Zero-spill NeoX + YaRN rotary embeddings with Cody-Waite `2*pi` reduction |

### `src/nn/` & `src/models/` — Reusable Primitives & Multi-Model Runtimes (Explicit Targets, Zero `GLOB`)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/nn/{ctx,tensor,norm,rope,linear,mlp,embedding,attn,moe,head}.{h,cpp}` | `seppia_nn` | `seppia::nn` | Trivially copyable, non-polymorphic primitives + `nn::Ctx::measure()` / `over()` / RAII `c.scope()` scratch bump allocator |
| `src/models/common/{registry,qcache,nvfp4_reorder,suffix,dflash2,vision}.{h,cpp}`, `{model,graph,stage,spec_helpers,weight_helpers}.h`, `dflash2_config.cpp`, `dflash2_kernels.cu`, `vision_kernels.cuh` | `seppia_models_common_host`, `seppia_models_common` | `seppia::models`, `seppia::qcache`, `seppia::draft`, `seppia::dflash2`, `seppia::models::vision_host`, `seppia::kernels::vision_common` | Model-agnostic `ModelRuntime` interface, `config.json` + GGUF auto-detection registry, header-only `GraphCache`/spec/weight helpers, DFlash2 block-diffusion drafter, shared vision host & CUDA kernels, NVFP4 reorder, qcache, suffix index |
| `src/models/inkling2/{arch,name_map,edit,weights,state,vision,dspark,inkling2}.{h,cpp}` + `kernels/{vision,draft}/` | `seppia_model_inkling2_host`, `seppia_model_inkling2` | `seppia::models::inkling2`, `seppia::draft`, `seppia::edit` | Self-contained Inkling-2-Mini runtime (`nn::Ctx` prefill/decode/vision scratch, SealKV, CUDA 12.8 conditional switch graphs, DSpark + hybrid drafter, edit loader) |
| `src/models/qwen4/{arch,placement,mtp,ple,qwen4,vision}.{h,cpp}`, `{forward,load,spec}.cpp`, `internal.h`, `kernels.{h,cu}`, `kernels/vision/` | `seppia_model_qwen4_host`, `seppia_model_qwen4` | `seppia::models::qwen4` | Self-contained Qwen4-35B-A3B runtime (GDN + GQA/QSA hybrid layers, 0-GiB host-RAM PLE n-gram table, per-expert GPU LRU cache, native MTP + DFlash2 drafters, W4A8 vision) |

### `src/text/`, `src/image/`, `src/engine/`, `src/serve/`, `src/cli/`, `web/`
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/text/{unicode,pyjson,jinja,tokenizer,chat}.{h,cpp}` | `seppia_text` [CPU] | `seppia::text` | Transparent `string_view` BPE tokenizer (+ GGUF embedded loader), Jinja templates, O(1) incremental `StreamParser`, `pyjson` |
| `src/image/{image.h,image.cpp,resize.cpp,stb_image_impl.cpp}` | `seppia_image` [CPU] | `seppia::image` | PNG/JPEG/GIF/BMP/WebP decode (ARM64-safe `libwebp` config), fast RGB `memcpy`, alpha checkerboard, flat box-filter resize, content-hash token IDs |
| `src/engine/{options,scheduler,fake}.{h,cpp}` | `seppia_engine_host` [CPU] | `seppia` | Single `Options` parser (only non-CLI `getenv` site), FIFO `Scheduler` (`CancelToken` cancellation), `FakeEngine` |
| `src/engine/{session.h,session.cpp,live.cpp,validate.h,validate.cpp}` | `seppia_engine_cuda` [CUDA `.cpp`] | `seppia` | 4-tier prefix reuse + `tier::Store` parking, `[seppia:perf]` emit, `open_engine()`, and `validate` logits driver |
| `src/serve/{http,openai,chat,telemetry}.{h,cpp}`, `web/index.html` → `${CMAKE_BINARY_DIR}/generated/serve/web_ui.h` | `seppia_serve` [CPU] | `seppia::serve` | OpenAI `/v1/chat/completions` (zero-copy `prompt_ids` move, `response_format` structured outputs), `/health`, `/v1/models`, `GET /v1/stats`, `GET /v1/logs`, `GET /` seppia chat UI (generated via `${CMAKE_COMMAND} -P` and listed in `seppia_serve` `SOURCES` for Ninja safety) |
| `src/cli/{args,banner,bench_suite,history,opencode,warm}.{h,cpp}`, `commands.h`, `{main,serve,bench,validate,doctor,warmup,suffix_build}.cpp` | `seppia` [CLI bin] | `seppia::cli`, `seppia::bench` | Unified `seppia` binary (`serve | bench | validate | doctor | warmup | suffix-build`), `llm-serving-bench v3.3` runner, `std::variant` `ArgParser`, ochre TTY banner |

---

## 4. Test Layout (`tests/<tier>/<target>_<name>.cpp`, Target-Scoped Linking)

Tiny helper-only library `seppia_test_support` (assertion macros + timing, no `main()` — every test TU defines `int main()`) links per test. All GPU tests (`l0` & `l1`) set `RESOURCE_LOCK gpu` and `SKIP_RETURN_CODE 77` (skip cleanly on GPU-less hosts or when `SEPPIA_MODEL_PATH` is unset); `-fno-fast-math -ffp-contract=off` is scoped strictly to L0 oracle TUs.
- **`tests/cpu/`** (`ctest -L cpu`, 33 CPU-only + CUDA-host tests):
  `core_parse_math`, `core_os_memory`, `core_safetensors`, `core_gguf`, `core_layout_pack`, `weights_policy`, `gpu_profile`, `kv_math`, `tier_host`, `disk_tier`, `draft_suffix`, `edit_parser`, `model_name_map`, `model_nvfp4_reorder`, `qcache`, `models_registry`, `models_qwen4`, `models_dflash2`, `models_lora`, `text_pyjson`, `text_tokenizer`, `text_stream`, `text_grammar`, `image_decode`, `engine_options`, `engine_scheduler`, `concurrency`, `serve_stats_http`, `serve_openai_spec`, `cli_hud`, `cli_ppl`, `cli_sampling_defaults`, `bench_suite` (plus CUDA-enabled `core_cuda_memory`, `nn_ctx`, `tier_auto_pin_note`).
- **`tests/l0/`** (`ctest -L l0`, 17 tests, GPU synthetic + FP64 oracles + bit-lock hashes):
  `nn_primitives`, `kernels_dense_gemv`, `kernels_moe_experts`, `kernels_moe_cache`, `kernels_attn_decode`, `kernels_attn_lb`, `kernels_attn_seal`, `kernels_attn_prefill`, `kernels_gqa_qsa`, `kernels_gdn`, `kernels_head_sample`, `kernels_pruned_unembed`, `dflash2_kernels`, `kernels_draft_block`, `kernels_vision_vit`, `kernels_qwen4_vision`, `kernels_bitlock`.
- **`tests/l1/`** (GPU + model weights):
  `model_layer`, `model_reuse`, `model_decode_graph` (eager vs graphed bit-identity via `Options::use_cuda_graphs`), `model_prefill`, `model_drafter`, `model_vision`.

---

## 5. CLI Serving Reference (`seppia serve` / `bench` / `validate`)

```bash
# 512K context + vision tower + DSpark drafter + pinned-RAM/NVMe KV parking on 24 GB GPUs
seppia serve /path/to/Inkling-2-Mini \
  --quant dense=int8,kv=k8v4,vision=int8 \
  --ctx auto --vision --spec \
  --kv-host-budget auto --kv-disk /tmp/seppia-kv --kv-disk-budget 64G
```

| Flag | Scope | Behavior |
|---|---|---|
| `--quant COMP=FMT[,...]` | All commands | Unified repeatable quantization spec (`dense={bf16,fp8,int8,int4}`, `exl3_dense={native,q8_0}`, `draft={int4,int8,bf16}`, `kv=<fmt>`, `vision={auto,bf16,fp8,int8,int4,w4a8}`). Legacy `--dense` and `--kv` flags are rejected. |
| `--ctx N\|auto` | All commands | Fixed context size or `auto` (`auto` fits up to `512K` tokens alongside `--vision` using remaining VRAM). |
| `--kv-grow on\|off` / `--no-kv-grow` | All commands | Elastic CUDA VMM KV allocation (default: `on`; env `SEPPIA_KV_GROW`). Maps `16K` tokens at boot and expands in `8K` slabs while shrinking/regrowing `moe-cache` slots with zero CUDA Graph recapture. |
| `--vision [auto\|on\|off\|PATH]` / `--no-vision` | All commands | Enable, disable, or point the ViT tower at an `mmproj-*.gguf` sidecar or Safetensors directory. |
| `--image-max-tokens N` | `serve` | Per-image cap on `40x40` vision tiles/tokens (default: `4096`); larger images downscale to fit. |
| `--max-image-tokens N` | `serve` | Total image-token cap across all images in a single request (default: `32768`). |
| `--max-images N` | `serve` | Max images accepted per request (default: `16`); extra attachments are dropped gracefully with a system note. |
| `--kv-host-budget SIZE\|auto\|off` | All commands | Pinned host-RAM KV prefix parking budget (`auto` sizes safely from available RAM). |
| `--kv-disk off\|auto\|DIR` / `--kv-disk-budget SIZE` | All commands | Optional NVMe disk spill tier behind host-RAM KV parking (`auto` uses `$SEPPIA_KV_DISK_DIR` or `~/.cache/seppia/kv`). |
| `--min-park-tokens N` | All commands | Minimum prompt length eligible for KV parking (default: `256`). |
| `--structured-outputs on\|off` / `--no-structured-outputs` | `serve` | Enforce OpenAI `response_format` (`json_object` / `json_schema`) via vendored XGrammar (default: `on`; `off` returns HTTP `400`). |
