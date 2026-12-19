# Qwen4 fork notes: split temperature, expert LoRA, and 393K / 12 GiB profiles

Fork branch: [`qwen4-seppia-393k`](https://github.com/Bezooom/seppia/tree/qwen4-seppia-393k), based on upstream `sfumato-ai/seppia` main at `9d62907`. The patch is also exported as `qwen4-seppia-393k.patch` in the deployment bundle.

## What is in the fork

### 1. Split thinking / answer temperature

The OpenAI-compatible chat endpoint accepts two optional float fields, always together:

- `thinking_temperature`
- `answer_temperature`

Both are in `[0, 2]`. If only one is sent, the server returns HTTP 400 with `'thinking_temperature' and 'answer_temperature' must be given together`. When the model finishes reasoning at the template's `think_close_token`, the sampler temperature switches from `thinking_temperature` to `answer_temperature` and stays there for the rest of the response. With `enable_thinking: false`, `answer_temperature` is used immediately.

Implementation points:

- request parsing and validation in `src/serve/openai.cpp`;
- sampler state fields in `include/seppia/types.h` / `include/seppia/engine.h`;
- token-triggered switch in the regular decode loop (`src/engine/loop_decode.cpp`);
- temperature sync before speculative rounds in the Qwen4 path (`src/models/qwen4/spec.cpp`), so verification does not keep sampling with the old temperature.

The switch was checked with identical runs (`seed=42`, same reasoning prefix, `thinking_temperature=0.9`): `answer_temperature=0.0` and `answer_temperature=2.0` produce different answer continuations. API validation was also checked: pair returns 200, a single field returns 400.

Example:

```bash
curl -s http://127.0.0.1:8003/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"2+2?"}],"max_tokens":32,"thinking_temperature":0.9,"answer_temperature":0.6,"top_p":0.95,"top_k":20}'
```

Without the pair, normal `temperature` behavior is unchanged.

#### Defaults from CLI / launch config

`seppia serve` also accepts the pair as default sampling flags:

- `--thinking-temperature F`
- `--answer-temperature F`

Both are in `[0, 2]` and must be given together; they cannot be combined with `--temperature`. Requests that omit `temperature` use these defaults: reasoning starts at `thinking_temperature`, switches to `answer_temperature` at the thinking close token, and `enable_thinking: false` starts at `answer_temperature`. A request that explicitly sets `temperature` overrides the split defaults; an explicit `thinking_temperature`/`answer_temperature` pair overrides them as well. Defaults are reported in `GET /v1/models` under `sampling_defaults`.

Launchers ``~/start_qwen4.sh`` and the flash ``seppia-qwen4/start_qwen4.sh`` pass `--thinking-temperature "${THINKING_TEMPERATURE-0.9}" --answer-temperature "${ANSWER_TEMPERATURE-0.6}"` by default; set both variables empty to disable the split.

### 2. Expert LoRA for Qwen4

Upstream Seppia already has LoRA folding for dense tensors and `ExpertLora` infrastructure used by other model families. This fork adds the Qwen4 `ffn_down_exps` path:

- `src/models/qwen4/load.cpp`: registers the batched expert projection (`experts=256`), aliases `ffn_down_exps` / `mlp.experts.down_proj`, and loads expert factors through `lora::read_moe_factors`;
- `src/models/qwen4/internal.h`: stores `kernels::moe::ExpertLora` in Qwen4 `MoeWeights`;
- `src/models/qwen4/forward.cpp`: passes expert LoRA into MoE prefill, and applies `kernels::moe::lora_down_decode` in decode/spill/cache paths using expert ids (`top_idx`), not cache slot ids.

Scope and limitations:

- only the expert `ffn_down_exps` projection is connected in the Qwen4 MoE path; other future expert projections are not wired;
- dense LoRA tensors (`self_attn.o_proj`, `linear_attn.out_proj`, `shared_expert.down_proj`) use the existing upstream path;
- the public `Qwen4-35B-A3B-Heretic-LoRA.gguf` tested here has 62 dense adapters and 31 expert adapters (`experts=256`, rank 2). Loading prints `folded LoRA into 62 dense tensor(s) (0.365 GiB) and 31 expert adapter(s)`; earlier partial loading of 62 dense only was a bug and is fixed in this branch;
- expert-LoRA decode uses the unfused MoE branch, so it is slower than no-LoRA on the same hardware.

### 3. Build compatibility

`std::to_array` constexpr uses in headers/sources were replaced with the project-local `seppia_to_array` helper for builds where `nvcc 12.4` runs with GCC 13 libstdc++ (`attempt to access expired storage`). The resulting binary used in this work is `build/sm86/seppia` (`v0.8.0`, sm_86). It links against CUDA 12 runtime libraries (`libcublasLt.so.12`, `libcudart.so.12`), unlike the upstream release binary which links CUDA 13 libraries.

## Qwen4 393K profile on RTX 3090 24 GiB

Command used by the launcher (`--ctx 393216`, `kv=seal2`, DFlash2 int8, `--embed-host on`):

```bash
LD_LIBRARY_PATH=/path/to/seppia/lib /path/to/seppia/bin/seppia serve \
  /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --model-id qwen4-35b-a3b --ctx 393216 --quant kv=seal2 \
  --drafter dflash2 --drafter-path /path/to/DFlash2 \
  --embed-host on --device 0 --host 127.0.0.1 --port 8003
```

Optional: add `--lora /path/to/Qwen4-35B-A3B-Heretic-LoRA.gguf` for the adapter tested here. No LoRA is the faster default and is recommended unless a better adapter is used.

Measured with the Seppia-1200 benchmark (`1200.json`, 1200 tasks, 20 open dialogues graded manually; the remaining 1180 are deterministic checks):

| Run at 393216 ctx, 1x RTX 3090 | Time | Wall throughput | Per-request decode average | Max request | Accept DFlash2 | Raw with dialogues | Normalized with dialogues |
|---|---:|---:|---:|---:|---:|---:|---:|
| No LoRA, split-temp 0.9/0.6 | 12.5 min | 340.9 tok/s | 420.6 tok/s | 701.2 tok/s | 3.66 tok/step | 1022/1200 (85.17%) | 1152/1200 (96.00%) |
| + Heretic-LoRA, split-temp 0.9/0.6 | 14.2 min | 315.8 tok/s | 394.5 tok/s | 652.4 tok/s | 3.70 tok/step | 802/1200 (66.83%) | 1147/1200 (95.58%) |

Notes on the numbers:

- raw strict checking rejects otherwise correct answers wrapped in Markdown (`**12:53**`, backticked Python literals, or an answer followed by an explanation); normalized rescoring applies answer extraction separately in `bench/rescore.py`, keeping raw scores intact;
- wall throughput includes prefill and benchmark pauses. Per-request decode average is computed from server logs (`chat ... tok_s=`), for 1222/1220 requests in the two runs; use the same metric when comparing engines;
- the 20 manual dialogue results are included in the `/1200` totals above (`197/200` for the no-LoRA `local_ru` group after adding 20 manual passes; `196/200` with LoRA);
- the no-LoRA run needed 72.6 s total prefill; the LoRA run 87.4 s;
- `Heretic-LoRA` did not improve normalized accuracy in this benchmark and reduced speed by about 7%; this is not the adapter used in external claims and is not evidence that a different adapter cannot help.

## RTX 3060 12 GiB profile

The 393K context profile does not fit a 12 GiB card. For 3060 12 GiB, use a shorter context and host-backed experts:

```bash
bash start_qwen4.sh --3060
# equivalent core flags in the portable launcher:
# --ctx 32768 --vram-budget 10gb --ple-io ram
```

Memory plan (`--gpu-plan` with `--vram-budget 10gb`, `--ctx 32768`): `FEASIBLE`.

- experts: `16.25 GiB` pinned host RAM budget, with a 5.23 GiB VRAM expert cache in the plan;
- PLE: `10.73 GiB` when pinned in host RAM (`--ple-io ram`) or `0 GiB` pinned with `--ple-io mmap` (page cache/SSD streaming);
- startup with the bundle binary/libs on the local 3090 using this profile showed `moe-cache 12/256 slots x 40 layers (4.92 GiB VRAM)`, `16.70 GiB pinned host`, `PLE io=mmap`, `max_model_len: 32768`.

On a machine with 64 GB RAM, use `--ple-io ram` (the launcher's `--3060` default) so the PLE is not re-read through page cache; the pinned total is about `16.7 + 10.73 = 27.4 GiB`, leaving room for the OS. If the host has less than 32 GB RAM, use `PLE_IO=mmap bash start_qwen4.sh --3060` instead. The 3060 is `sm_86`, the same architecture as the 3090, so the `sm86` binary runs without rebuilding.

Expect slower generation on 12 GiB because most experts are read from host RAM over PCIe, and `--ctx 393216` is not realistic there. Context can be raised within the plan, for example `CTX=65536 bash start_qwen4.sh --3060`; larger contexts compete with the expert cache and reduce speed.

## Deployment bundle

The portable directory contains `bin/seppia`, `lib/` (CUDA 12 runtime libraries), `models/Qwen4-35B-A3B/{UD-IQ4_XS,DFlash2,lora}`, `start_qwen4.sh`, `README.md`, `patches/qwen4-seppia-393k.patch`, and `bench/` (`1200.json`, `bench.py`, `rescore.py`, `REPORT_393K.md`, the result card). It can be run directly from Ventoy or copied to local disk:

```bash
bash start_qwen4.sh          # 393K on 24 GiB GPU
bash start_qwen4.sh --3060   # 32K, 10 GB VRAM budget, PLE ram on 64 GB host
bash start_qwen4.sh --lora   # optional Heretic LoRA
bash start_qwen4.sh --status
bash start_qwen4.sh --stop
GPU=1 PORT=8004 bash start_qwen4.sh
```

The launcher keeps per-port log/pid files (`~/seppia-qwen4-$PORT.log` / `.pid`) and stops only the server on that port.
