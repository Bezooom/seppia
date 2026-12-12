#pragma once

#include "core/math.h"
#include "core/os.h"
#include "seppia/engine.h"
#include "test_support.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace seppia::test::l1 {

inline bool skip_without_gpu() noexcept {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        std::printf("SKIP: no CUDA GPU available (%s)\n", cudaGetErrorString(err));
        return true;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        (void)cudaGetLastError();
        std::printf("SKIP: cudaSetDevice(0) failed\n");
        return true;
    }
    return false;
}

inline std::optional<std::filesystem::path> skip_unless_gpu_and_model() {
    if (skip_without_gpu()) return std::nullopt;
    const std::string env = os::env_var("SEPPIA_MODEL_PATH");
    if (env.empty()) {
        std::printf("SKIP: SEPPIA_MODEL_PATH is not set\n");
        return std::nullopt;
    }
    std::filesystem::path p(env);
    if (!std::filesystem::exists(p)) {
        std::printf("SKIP: SEPPIA_MODEL_PATH does not exist: %s\n", p.string().c_str());
        return std::nullopt;
    }
    return p;
}

inline Options make_base_options(const std::filesystem::path& model_path,
                                 int ctx_tokens = 4096,
                                 bool use_cuda_graphs = true,
                                 bool enable_vision = false) {
    Options opt;
    opt.model_path = model_path;
    opt.use_cuda_graphs = use_cuda_graphs;
    opt.preset = gpu::Preset::auto_pick;
    opt.overrides.ctx = gpu::CtxLimit{gpu::CtxMode::fixed, ctx_tokens};
    opt.overrides.drafter = draft::Kind::none;
    opt.overrides.has_vision = enable_vision;
    return opt;
}

struct GenOut {
    std::vector<int32_t> tokens;
    GenerateStats stats{};
};

inline GenOut run_generate(Engine& engine, std::span<const int32_t> ids, int max_new_tokens,
                           const Sampling& sampling, std::span<const PromptImage> images = {}) {
    GenOut out;
    out.stats = engine.generate(
        Prompt{ids, images}, max_new_tokens, sampling, {},
        [&](std::span<const int32_t> chunk) {
            out.tokens.insert(out.tokens.end(), chunk.begin(), chunk.end());
            return true;
        });
    return out;
}

inline Sampling greedy_sampling() noexcept {
    Sampling sp;
    sp.temperature = 0.0f;
    return sp;
}

inline std::vector<int32_t> make_random_ids(uint64_t seed, int n) {
    std::vector<int32_t> ids(static_cast<std::size_t>(n));
    uint64_t s = seed;
    for (int32_t& id : ids) {
        s = math::splitmix64(s);
        id = static_cast<int32_t>(1000 + (s % 50000));
    }
    return ids;
}

}  // namespace seppia::test::l1
