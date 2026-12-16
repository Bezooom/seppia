#pragma once

#include "models/deepseek/load.h"
#include "models/deepseek/state.h"
#include "nn/ctx.h"
#include "seppia/edit.h"
#include "seppia/gpu_facts.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::models::deepseek {

struct ForwardArgs {
    int tokens = 0;
    int pos_base = 0;
    const int32_t* pos_dev = nullptr;
    const int32_t* tok_dev = nullptr;
    const __nv_bfloat16* embed_override_dev = nullptr;
    const uint8_t* image_mask_dev = nullptr;
    std::span<const int32_t> host_tokens{};
    std::span<const int32_t> prev_tokens{};
    bool record_taps = false;
    bool compute_logits = true;
    bool allow_prompt_skip = false;
    bool use_pruned_head = false;
    int pruned_top_k = 0;
    int max_ctx_tokens = 0;
    bool update_cache = true;
    __nv_bfloat16* taps_out_dev = nullptr;
    float* logits_out_dev = nullptr;
};

std::size_t measure_scratch_bytes(const LoadedWeights& weights, const gpu::Facts& facts,
                                  const gpu::Paths& paths, int max_chunk_tokens,
                                  int max_ctx_tokens = 0);

void run_forward(nn::Ctx& c, const LoadedWeights& weights, RuntimeState& state,
                 const edit::Plan& edit_plan, const gpu::Facts& facts, const gpu::Paths& paths,
                 const ForwardArgs& args);

}  // namespace seppia::models::deepseek
