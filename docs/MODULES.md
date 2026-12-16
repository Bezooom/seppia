# Seppia · Module Map, File Names & Namespaces (Blueprint v4)

Seppia builds explicit `STATIC` targets for core, edit, lora, nn, models, and most kernel libraries (with `seppia_library()` used only on flat non-model utility folders; `*_120a.cu` is filtered out of `seppia_kernels_moe` into a dedicated `CUDA_ARCHITECTURES 120a-real` / `CUDA_SEPARABLE_COMPILATION OFF` object library when CUDA Toolkit >= 12.8 and `sm_120a` is enabled; `SEPPIA_HAS_SM120A=1` is exported `PUBLIC` on `seppia_core_cuda` so both `seppia_gpu_cuda` and `seppia_kernels_moe` agree). Every `.h` file is 100% NVCC-free; `__device__`/PTX templates live strictly in `.cuh` (included only by `.cu`). Pure-host CUDA API wrappers compile as `.cpp` against `CUDA::cudart` (zero `nvcc` overhead). Calls go strictly downward — zero cycles.

---

## 1. Static-Library Dependency DAG

All CPU libraries link `seppia_core_host` (`perf.h` has zero `include/seppia/` deps; `convert.h`/`gguf.h` share header-only `weights::Storage`). `seppia_kernels_blas` (`CUDA::cublasLt`) is linked by `seppia_lora`, `seppia_nn`, and transitively by `seppia_models_common` / `seppia_model_inkling2` / `seppia_model_qwen4` (never by `attn`, `dense`, `moe`, `gdn`, `control`, or `head`). All `*_cuda` and `seppia_kernels_*` targets link `seppia_core_cuda`.

```text
seppia (single CLI binary: src/cli)
  ├── seppia_serve (src/serve + generated web_ui.h)         [CUDA-free]
  │     ├── seppia_engine_host (src/engine: fake, options, scheduler, session) [CUDA-free]
  │     │     ├── seppia_gpu_host (src/gpu/profile.cpp)     [CUDA-free]
  │     │     ├── seppia_tier_host (src/tier: disk, slab)   [CUDA-free]
  │     │     ├── seppia_models_common_host                 [CUDA-free: dflash2_config, logprob_math, nvfp4_reorder, qcache, registry, suffix]
  │     │     │     ├── seppia_edit_host (src/edit/parse.cpp) [CUDA-free]
  │     │     │     ├── seppia_model_inkling2_host          [CUDA-free: name_map, probe, prompt_format]
  │     │     │     │     └── seppia_lora_host (src/lora: keys, stack, stack_parse) [CUDA-free]
  │     │     │     └── seppia_model_qwen4_host             [CUDA-free: placement, ple, probe, prompt_format]
  │     │     └── seppia_weights (src/weights)              [CUDA-free]
  │     ├── seppia_text (src/text)                          [CUDA-free]
  │     └── seppia_image (src/image)                        [CUDA-free]
  ├── seppia_text
  ├── seppia_image
  └── seppia_engine_cuda (src/engine: live, validate)       [CUDA .cpp]
        ├── seppia_engine_host
        ├── seppia_edit (src/edit/upload.cpp)               [CUDA .cpp]
        ├── seppia_tier_cuda (src/tier: host_ram, make)     [CUDA .cpp: hugepage DMA + event fence]
        ├── seppia_gpu_cuda (src/gpu: device, cluster_probe) [CUDA: gpu::read() Facts; inherits SEPPIA_HAS_SM120A]
        ├── seppia_models_common (src/models/common)        [explicit target: dflash2, logprob_capture, vision, header-only GraphCache]
        ├── seppia_model_inkling2 (src/models/inkling2)     [explicit target: Inkling-2-Mini + vision/draft kernels]
        └── seppia_model_qwen4 (src/models/qwen4)           [explicit target: Qwen4-35B-A3B + MTP + PLE + vision kernels]
              ├── seppia_model_{inkling2,qwen4}_host
              ├── seppia_models_common
              ├── seppia_lora (src/lora/fold.cu)            [explicit target: GPU LoRA/DoRA/Kron/LoHa fold]
              ├── seppia_nn (src/nn)                        [explicit target: ctx, tensor, norm, linear, mlp, embedding, attn, moe, head]
              └── seppia_kernels_{attn,blas,control,dense,gdn,head,moe,norm,rope}
                    ├── seppia_kernels_common               [STATIC: src/kernels/common/l2.cu + .cuh headers]
                    └── seppia_core_cuda                    [CUDA .cpp: arena, graph, heap, memory, uploader]
                          └── seppia_core_host              [CUDA-free leaf: zero include/seppia/ deps]
```

**CPU-only build (`SEPPIA_ENABLE_CUDA=OFF`, preset `cpu-tests`):** builds every CUDA-free library (`seppia_core_host`, `seppia_edit_host`, `seppia_weights`, `seppia_gpu_host`, `seppia_tier_host`, `seppia_lora_host`, `seppia_models_common_host`, `seppia_model_inkling2_host`, `seppia_model_qwen4_host`, `seppia_text`, `seppia_image`, `seppia_engine_host`, `seppia_serve`) and all 38 pure-CPU `tests/cpu/*.cpp` + `tests/fuzz/fuzz_corpus_replay.cpp` targets with zero `#ifdef SEPPIA_ENABLE_CUDA` hacks and zero CUDA headers. Each test links ONLY the library it tests.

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
| `include/seppia/engine.h` | `seppia` | `CancelToken`, `TokenConstraint`, `Sampling`, `PromptImage`, `Prompt`, `ReuseMode`, `FinishReason`, `TokenLogprob`, `WarmStats`, `GenerateStats`, `LiveStats`, `PleIoPreference`, `Options`, `Engine`, `open_engine()` |

---

## 3. Source Tree (`src/`, Explicit Targets, Zero Stutter)

### `src/core/` (host targets) — `seppia_core_host` (100% CUDA-free leaf, zero `include/seppia/` deps in `perf.h`)
| File | Namespace | One-Line Job |
|---|---|---|
| `check.h` | `seppia` | `SEPPIA_UNREACHABLE()`, `SEPPIA_CHECK()` host boundary invariant macros |
| `convert.h` | `seppia` | Exact `bf16_to_f32`, `f32_to_bf16`, `f16_to_f32`, `f32_to_f16` (uses unified `weights::Storage` — no duplicate `DType`) |
| `math.h` | `seppia::math` | `align_up()`, `ceil_div()`, `splitmix64()` |
| `parse.h` | `seppia::parse` | `fail()`, `ascii_lower()`, `named()`, `name_of()`, `bytes()` |
| `string_map.h` | `seppia` | Transparent heterogeneous `StringHash` and `StringMap<V>` for zero-alloc `string_view` lookups |
| `bump.h` | `seppia` | Dual-pass `Bump::measure()` / `over()` / `fork()` / `take_max()` |
| `layout.h`, `layout.cpp` | `seppia::layout` | `Slot`, `Placement`, `pack_slots()` greedy largest-first lifetime interval packer |
| `log.h`, `log.cpp` | `seppia::log` | Atomic single-`fwrite` structured `<word> key=value` stderr logger + `spdlog` init |
| `perf.h`, `perf.cpp` | `seppia::perf` | Zero-seam `[seppia:perf]` telemetry `Gate`/`Summary`/`State` (incl. `moe_mma` guard) + header-only NVTX3 `Range` |
| `os.h`, `os/direct_io_internal.h`, `os/{direct_io,fs,mapped,mem,proc,term}.cpp` | `seppia::os`, `seppia::env` | `MappedFile` (RAII `mmap` + direct/cached I/O), `DirectWriter` (`io_uring`/Win32 Overlapped), `AsyncPrefaulter`, `open_file_write`/`sync_file`/`atomic_replace`, cgroup v1/v2 `HostMemInfo`, `env::{str,integer,integer_or,floating,floating_or,flag}` |
| `safetensors.h`, `safetensors.cpp` | `seppia::safetensors` | Zero-copy mmap `File` + sharded `Bundle` (`index.json`) with transparent `string_view` lookup |
| `gguf.h`, `gguf.cpp` | `seppia::gguf` | Model-agnostic GGUF v3 zero-copy mmap `File` (13 KV types, alignment default 32, row-checked offsets, `ggml_type` 40 -> `nvfp4_ggml`) |
| `checkpoint.h`, `checkpoint.cpp` | `seppia::checkpoint` | Unified `Bundle` over Safetensors or GGUF exposing `find()`, `require()`, `read_bytes()`, `read_f32()` |

### `src/core/` (CUDA targets) — `seppia_core_cuda` (100% `.cpp`, zero `nvcc`, single `seppia::cuda` namespace)
| File | Namespace | One-Line Job |
|---|---|---|
| `cuda_check.h` | `seppia::cuda` | `CUDA_CHECK()`, `check()`, semantic cold-path `Stream` drains `sync_download()`, `sync_setup()`, `drain_teardown()` |
| `stream.h` | `seppia::cuda` | RAII `OwnedStream` and `Event` (`cudaEventDisableTiming`) + `Event` drains `sync_download()`, `sync_stage()`, `sync_setup()`, `sync_diagnostic()`, `drain_teardown()` |
| `heap.h`, `heap.cpp` | `seppia::cuda` | CUDA VMM `Heap` querying `cuMemGetAllocationGranularity(MINIMUM)` + VA pre-reservation |
| `arena.h`, `arena.cpp` | `seppia::cuda` | Single-allocation `Arena` consuming `layout::pack_slots()` |
| `memory.h`, `memory.cpp` | `seppia::cuda` | RAII `DeviceBuffer`, `PinnedHost`, `MappedHost`, budget-checked `try_pin()` / `try_map()` (stream-ordered async ops only) |
| `graph.h`, `graph.cpp` | `seppia::cuda` | RAII `Graph` + CUDA 12.8 conditional `SWITCH` node handles (`capture()`, `launch(stream)`, move-only) |
| `uploader.h`, `uploader.cpp` | `seppia::cuda` | Batched `Uploader` (2×64 MiB pinned bounce buffers + 4-thread `pread` pool for Safetensors & GGUF) |

### Seam & Adaptation Modules (`weights/`, `gpu/`, `tier/`, `lora/`, `edit/`)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/weights/{policy.cpp,repack_moe.{h,cpp}}` | `seppia_weights` [CPU] | `seppia::weights` | `parse_overrides()`, `resolve()`, `summarize()`, `hash()`, plus host in-place/batched `16x256` `s8tc` MoE super-tile repacking (`repack_moe_s8tc_host_*`) |
| `src/gpu/profile.cpp` | `seppia_gpu_host` [CPU] | `seppia::gpu` | Pure CPU `is_supported()`, `pick()`, `describe()`, `fit_ctx()` |
| `src/gpu/{device.cpp,cluster_probe.cu}` | `seppia_gpu_cuda` [CUDA] | `seppia::gpu` | `gpu::read()` querying all `Facts` once at startup (exact `cc == 120` `SEPPIA_HAS_SM120A`, cluster size `>= 2`, CUDA 12.8 `SWITCH`) |
| `src/tier/{budget.h,prefix.h,slab.{h,cpp},disk.{h,cpp}}` | `seppia_tier_host` [CPU] | `seppia::tier` | Auto host-RAM budget calculator (`budget.h`), `Slab` first-fit gap allocator, LRU eviction, prefix matching, and NVMe disk KV parking tier |
| `src/tier/{host_ram.cpp,make.cpp}` | `seppia_tier_cuda` [CUDA `.cpp`] | `seppia::tier` | `HostRam` (2 MiB hugepage pinned slab + per-entry `cuda::Event` fence + optional `spill_tier`) & `tier::make()` |
| `src/lora/{lora.h,stack_types.h,keys.cpp,stack.cpp,stack_parse.cpp}` | `seppia_lora_host` [CPU] | `seppia::lora` | Model-agnostic LoRA/DoRA/Kronecker/LoHa adapter key parsing & multi-adapter stacking |
| `src/lora/{fold.cu,lora_internal.cuh}` | `seppia_lora` [CUDA] | `seppia::lora` | GPU weight folding for dense and MoE LoRA adapters |
| `src/edit/{edit.h,parse.cpp}` | `seppia_edit_host` [CPU] | `seppia::edit` | Activation ablation & steering Safetensors parser (`ParsedPlan`) |
| `src/edit/upload.cpp` | `seppia_edit` [CUDA `.cpp`] | `seppia::edit` | Packs parsed ablation/steering vectors into a single 16B-aligned `cuda::DeviceBuffer` |

### `src/kernels/` — Pure Compute Primitives (Zero Alloc, Zero Sync, Zero Mutable `__device__` Mailboxes)
Every kernel header exposes a `Workspace` struct + CPU-callable `WorkspaceBytes { scratch_bytes, counter_bytes } workspace_bytes(const gpu::Facts&, const gpu::Paths&, ...)` so transient scratch packs with phase lifetimes while persistent zero-initialized atomic CTA counters get non-aliasing `[0, inf)` lifetime in `layout::pack_slots()`.
| Subfolder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `common/{l2.cu,l2.h,arch.cuh,attr_cache.h,convert.cuh,dispatch.cuh,exl3_device.cuh,expert_types.h,fp8x.cuh,l2.cuh,mma.cuh,pdl.cuh,quant_blocks.cuh,s8tc_moe_layout.h,topk.cuh,tree_spec.h}` | `seppia_kernels_common` [`STATIC`] | `seppia::kernels` | L2 cache helpers (`l2.cu`), unified PDL (`pdl_wait_fenced`), MMA (`m16n8k16`/`ldmatrix`/`movmatrix`), BF16/INT8 converts, per-arch FP8, `16x256` `s8tc` MoE super-tile layout (`s8tc_moe_layout.h`), EXL3 & GGUF K-quant block decoders |
| `blas/{blas.h,blas.cpp}` | `seppia_kernels_blas` [CUDA `.cpp`] | `seppia::kernels::blas` | ONE cached cuBLASLt `Plan` cache + `gemm()` + `check()` (`CUDA::cublasLt` linked here only) |
| `attn/{attn.h,gqa_qsa.h,common.cuh,kv_codec.cuh,seal_codec.cuh,gqa_common.cuh,decode_*.cu,prefill*.cu,gqa_*.cu,qsa_indexer.cu,seal_pack.cu,dispatch.cpp}` | `seppia_kernels_attn` | `seppia::kernels::attn` | Seam 2: BF16/FP8, low-bit (`int8`/`k8v4`/`int4`/`fp4`/`tq4`/`tq3`), SealKV (`seal4`/`seal42`/`seal3`/`seal2`), and Qwen4 GQA + QSA sparse attention |
| `dense/{dense.h,small_gemm.h,weight_tile.cuh,gate_common.cuh,reduce.cuh,gemv.cu,dequant.cu,exl3_dense.cu,mix.cu,gates.cu,router.cu,rows.cu,s8tc.cu,s8tc_tiles.cuh,small_gemm.cu}` | `seppia_kernels_dense` | `seppia::kernels::dense` | Seam 5: `WeightTile<Fmt>` decode GEMV/proj/head, EXL3 dense, `s8tc` INT8 TC GEMM, `dequant_rows()`, `mix` (fused ablation+steer), `gates`, `router`, `embed`, prefill row ops |
| `moe/{moe.h,cache.h,moe_device.cuh,up.cu,down.cu,exl3_moe.cu,lora.cu,repack.cu,route.cu,s8tc.cu,wgemm.cu,cache.cu}` (+ optional `{up,down}_120a.cu`) | `seppia_kernels_moe` | `seppia::kernels::moe` | Seam 5: decode `up`/`down` (`fp8_block` native HF block-128 FP8, NVFP4, MXFP8, K-quants, IQ4_XS), zero-VRAM `16x256` coalesced `s8tc` super-tiles (`repack.cu`, `s8tc.cu`), EXL3 MoE, fused MoE LoRA, prefill `route`, grouped `wgemm`, and on-device GPU per-expert LRU slot cache (`cache.cu`) |
| `gdn/{gdn.h,gdn_device.cuh,conv1d.cu,norm_gated.cu,prefill.cu,recurrent.cu}` | `seppia_kernels_gdn` | `seppia::kernels::gdn` | Gated DeltaNet recurrent/prefill, causal conv1d, and sigmoid-gated RMSNorm for Qwen4 |
| `control/{control.h,ops.cu}` | `seppia_kernels_control` | `seppia::kernels::control` | Pipelined width-1 chain advance/undo, verify rollback, CUDA conditional switch ops |
| `head/{head.h,head_device.cuh,pruned_unembed.h,select.cu,radix.cu,bitmask.cu,penalties.cu,pruned_unembed.cu}` | `seppia_kernels_head` | `seppia::kernels::head` | Vectorized `argmax`, exact Tensor Core pruned unembed across all 21 `(DenseFormat, DenseLayout)` pairs (`13` `row_major` + `8` `s8tc_16x32`), GPU grammar bitmask, penalties, top-k/top-p radix sampling, Gumbel-max |
| `norm/{norm.h,norm.cu}` | `seppia_kernels_norm` | `seppia::kernels::norm` | RMSNorm, LayerNorm, GELU, SiLU, SwiGLU, residual/bias ops |
| `rope/{rope.h,rope.cu}` | `seppia_kernels_rope` | `seppia::kernels::rope` | Zero-spill NeoX + YaRN rotary embeddings with Cody-Waite `2*pi` reduction |

### `src/nn/` & `src/models/` — Reusable Primitives & Multi-Model Runtimes (Explicit Targets, Zero `GLOB`)
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/nn/{ctx.h,tensor.h,nn_internal.h}`, `{norm,linear,mlp,embedding,attn,moe,head}.{h,cpp}` | `seppia_nn` | `seppia::nn` | Trivially copyable, non-polymorphic primitives + `nn::Ctx::measure()` / `over()` / RAII `c.scope()` scratch bump allocator |
| `src/models/common/{registry,qcache,nvfp4_reorder,suffix,dflash2,logprob_capture,logprob_math,vision}.{h,cpp}`, `{model,graph,stage,head_policy,probe_helpers,pruned_head,spec_helpers,weight_helpers}.h`, `dflash2_config.cpp`, `dflash2_kernels.cu`, `vision_kernels.cuh` | `seppia_models_common_host`, `seppia_models_common` | `seppia::models`, `seppia::qcache`, `seppia::draft`, `seppia::dflash2`, `seppia::models::vision_host`, `seppia::kernels::vision_common` | Model-agnostic `ModelRuntime` interface, `config.json` + GGUF auto-detection registry, header-only `GraphCache`/`PrunedHead`/spec/weight helpers, DFlash2 block-diffusion drafter, logprob capture/math, shared vision host & CUDA kernels, NVFP4 reorder, qcache, suffix index |
| `src/models/inkling2/{arch.h,runtime_internal.h}`, `{name_map,probe,prompt_format,weights,state,vision,dspark,inkling2}.{h,cpp}`, `{decode,prefill,spec}.cpp` + `kernels/{vision,draft}/` | `seppia_model_inkling2_host`, `seppia_model_inkling2` | `seppia::models::inkling2`, `seppia::draft` | Self-contained Inkling-2-Mini runtime (`nn::Ctx` prefill/decode/vision scratch, SealKV, CUDA 12.8 conditional switch graphs, DSpark + hybrid drafter) |
| `src/models/qwen4/{arch.h,internal.h,mtp_window.h}`, `{placement,probe,prompt_format,mtp,ple,qwen4,vision}.{h,cpp}`, `{forward,load,spec}.cpp`, `kernels.{h,cu}`, `kernels/vision/` | `seppia_model_qwen4_host`, `seppia_model_qwen4` | `seppia::models::qwen4` | Self-contained Qwen4-35B-A3B runtime (GDN + GQA/QSA hybrid layers, 0-GiB host-RAM PLE n-gram table, per-expert GPU LRU cache, native MTP + DFlash2 drafters, W4A8 vision) |

### `src/text/`, `src/image/`, `src/engine/`, `src/serve/`, `src/cli/`, `web/`
| Folder & Files | Library | Namespace | One-Line Job |
|---|---|---|---|
| `src/text/{unicode,pyjson,jinja,tokenizer,chat,grammar}.{h,cpp}`, `chat_internal.h`, `chat_stream.cpp` | `seppia_text` [CPU] | `seppia::text` | Transparent `string_view` BPE tokenizer (+ GGUF embedded loader), Jinja templates, O(1) incremental `StreamParser`, `pyjson`, XGrammar integration |
| `src/image/{image.h,image.cpp,resize.cpp,stb_image_impl.cpp}` | `seppia_image` [CPU] | `seppia::image` | PNG/JPEG/GIF/BMP/WebP decode (ARM64-safe `libwebp` config), fast RGB `memcpy`, alpha checkerboard, flat box-filter resize, content-hash token IDs |
| `src/engine/{options,scheduler,session,fake}.{h,cpp}` | `seppia_engine_host` [CPU] | `seppia` | Single `Options` parser (only non-CLI `getenv` site), FIFO `Scheduler` (`CancelToken` cancellation), 4-tier prefix-reuse `Session`, `FakeEngine` |
| `src/engine/{live.cpp,validate.h,validate.cpp}` | `seppia_engine_cuda` [CUDA `.cpp`] | `seppia` | Live GPU engine (`open_engine()`), `[seppia:perf]` emit, and `validate` logits driver |
| `src/serve/{http,openai,chat,protocol,telemetry}.{h,cpp}`, `{anthropic,responses}.cpp`, `auth.h`, `web/index.html` -> `${CMAKE_BINARY_DIR}/generated/serve/web_ui.h` | `seppia_serve` [CPU] | `seppia::serve` | OpenAI `/v1/chat/completions` & `/v1/responses`, Anthropic `/v1/messages`, constant-time API key auth (`auth.h`), unified SSE/protocol layer (`protocol.{h,cpp}`), structured outputs, `logprobs`, `/health`, `/v1/models`, `GET /v1/stats`, `GET /v1/logs`, `GET /` seppia chat UI |
| `src/cli/{args,banner,bench_suite,doctor,history,hud,opencode,ppl_eval,sampling_defaults,sfumato_ui,warm}.{h,cpp}`, `commands.h`, `{main,serve,bench,ppl,validate,warmup,suffix_build}.cpp` | `seppia` [CLI bin] | `seppia::cli`, `seppia::bench` | Unified `seppia` binary (`serve \| warmup \| suffix-build \| bench \| ppl \| validate \| doctor`), `llm-serving-bench v3.3` runner, teacher-forced perplexity (`ppl`), HUD, `ArgParser` |

---

## 4. Test Layout (`tests/<tier>/<target>_<name>.cpp`, Target-Scoped Linking)

Tiny helper-only library `seppia_test_support` (assertion macros + timing, no `main()` — every test TU defines `int main()`) links per test. All GPU tests (`l0` & `l1`) set `RESOURCE_LOCK gpu` and `SKIP_RETURN_CODE 77` (skip cleanly on GPU-less hosts or when `SEPPIA_MODEL_PATH` is unset); `-fno-fast-math -ffp-contract=off` is scoped strictly to L0 oracle TUs; `scripts/check_cuda_sanitizers.py` auto-discovers all `-L l0` tests via CTest for `memcheck`/`synccheck`/`racecheck`/`initcheck`. Total registered tests in [CMakeLists.txt](../CMakeLists.txt): **73** (**41 `cpu`** [38 pure CPU-only + 3 CUDA-enabled], **25 `l0`**, **7 `l1`**).

- **`tests/cpu/` & `tests/fuzz/`** (`ctest -L cpu`, 41 tests = 38 CPU-only + 3 CUDA-enabled):
  `core_parse_math`, `core_safetensors`, `core_gguf`, `core_layout_pack`, `core_os_memory`, `weights_policy`, `gpu_profile`, `kv_math`, `tier_host`, `draft_suffix`, `disk_tier`, `edit_parser`, `model_name_map`, `model_nvfp4_reorder`, `qcache`, `models_registry`, `models_lora`, `models_qwen4`, `models_logprob_capture`, `models_dflash2`, `text_pyjson`, `text_tokenizer`, `text_stream`, `text_grammar`, `image_decode`, `engine_options`, `cli_sampling_defaults`, `engine_scheduler`, `engine_session`, `serve_stats_http`, `serve_openai_spec`, `serve_http_torture`, `concurrency`, `stack_headroom`, `fuzz_corpus_replay`, `bench_suite`, `cli_ppl`, `cli_hud` (plus CUDA-enabled `core_cuda_memory`, `tier_auto_pin_note`, `nn_ctx`).
- **`tests/l0/`** (`ctest -L l0`, 25 tests, GPU synthetic + FP64 oracles + bit-lock hashes + `check_cuda_sanitizers.py`):
  `models_logprob_capture_gpu`, `tier_disk_pinned`, `nn_primitives`, `models_lora_fold`, `kernels_dense_gemv`, `kernels_moe_experts`, `kernels_moe_lora`, `kernels_moe_cache`, `kernels_attn_decode`, `kernels_attn_lb`, `kernels_attn_seal`, `kernels_attn_prefill`, `kernels_gqa_qsa`, `kernels_head_sample`, `kernels_pruned_unembed`, `kernels_pdl_graph`, `kernels_fuzz`, `dflash2_kernels`, `kernels_draft_block`, `kernels_vision_vit`, `kernels_qwen4_vision`, `kernels_bitlock`, `residency_and_graph_parity`, `kernels_gdn`, `kernels_exl3`.
- **`tests/l1/`** (`ctest -L l1`, 7 tests, GPU + model weights):
  `model_contract`, `model_layer`, `model_reuse`, `model_decode_graph` (eager vs graphed bit-identity via `Options::use_cuda_graphs`), `model_prefill`, `model_drafter`, `model_vision`.

---

## 5. CLI Serving Reference (`seppia serve` / `bench` / `ppl` / `validate`)

> For the complete flag, alias, profile, warmup preset, and `SEPPIA_*` environment variable reference across all 7 subcommands (`serve`, `warmup`, `suffix-build`, `bench`, `ppl`, `validate`, `doctor`), see [CLI.md](CLI.md).

```bash
# 512K context + vision tower + DSpark drafter + pinned-RAM/NVMe KV parking on 24 GB GPUs
seppia serve /path/to/Inkling-2-Mini \
  --quant dense=int8,kv=k8v4,vision=int8 \
  --ctx auto --vision --spec \
  --kv-host-budget auto --kv-disk /mnt/stash4t/seppia-kv --kv-disk-budget 64G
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

---

## 6. Planned / Roadmap Specs

- **[Continuous Batched Decode (`B > 1`), 3-Tier Prompt Caching & Cloud Provider Hosting](specs/batched_decode.md):** Approved architecture spec for unified paged KV (`B = 1..32`), RadixTree 3-tier prefix cache with exact multi-tenant isolation, and zero-regression `B = 1` speculative handoff.
