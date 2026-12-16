#pragma once

#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::blas {

inline constexpr std::size_t k_default_workspace_bytes = std::size_t{32} << 20;

void prewarm(int device_id, Stream stream = nullptr);

void bf16_gemm(const void* x, int ldx, const void* w, int ldw, void* y, int ldy, bool y_f32,
               int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
               gpu::PrefillGemmPath path = gpu::PrefillGemmPath::heuristic, int sms = 0);

bool try_bf16_gemm(const void* x, int ldx, const void* w, int ldw, void* y, int ldy, bool y_f32,
                   int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
                   bool trans_w = true,
                   gpu::PrefillGemmPath path = gpu::PrefillGemmPath::heuristic, int sms = 0);

bool fp8_gemm(const void* x_fp8, int ldx, const void* w_fp8, int ldw, void* y, int ldy, bool y_f32,
              int m, int n, int k, bool fast_accum, void* workspace, std::size_t workspace_bytes,
              Stream stream, gpu::PrefillGemmPath path = gpu::PrefillGemmPath::heuristic,
              int sms = 0);

bool int8_gemm(const void* x_i8, int ldx, const void* w_i8, int ldw, int32_t* y_i32, int ldy,
               int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
               gpu::PrefillGemmPath path = gpu::PrefillGemmPath::heuristic, int sms = 0);

}  // namespace seppia::kernels::blas
