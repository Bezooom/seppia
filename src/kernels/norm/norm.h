#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::norm {

void rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* weight, int rows, int cols, float eps, __nv_bfloat16* out,
              cudaStream_t stream);
void rms_norm(const __half* x, const __half* weight, int rows, int cols, float eps, __half* out, cudaStream_t stream);
void rms_norm(const __nv_bfloat16* x, const float* weight, int rows, int cols, float eps, __nv_bfloat16* out,
              cudaStream_t stream);
void rms_norm(const float* x, const float* weight, int rows, int cols, float eps, __nv_bfloat16* out,
              cudaStream_t stream);
void rms_norm(const __half* x, const float* weight, int rows, int cols, float eps, __half* out, cudaStream_t stream);

void layer_norm(const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, int rows, int cols,
                float eps, __nv_bfloat16* out, cudaStream_t stream);
void layer_norm(const __nv_bfloat16* x, const __half* weight, const __half* bias, int rows, int cols, float eps,
                __nv_bfloat16* out, cudaStream_t stream);
void layer_norm(const __nv_bfloat16* x, const float* weight, const float* bias, int rows, int cols, float eps,
                __nv_bfloat16* out, cudaStream_t stream);
void layer_norm(const __half* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, int rows, int cols, float eps,
                __half* out, cudaStream_t stream);
void layer_norm(const __half* x, const __half* weight, const __half* bias, int rows, int cols, float eps, __half* out,
                cudaStream_t stream);
void layer_norm(const __half* x, const float* weight, const float* bias, int rows, int cols, float eps, __half* out,
                cudaStream_t stream);
void layer_norm(const float* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, int rows, int cols, float eps,
                float* out, cudaStream_t stream);
void layer_norm(const float* x, const __half* weight, const __half* bias, int rows, int cols, float eps, float* out,
                cudaStream_t stream);
void layer_norm(const float* x, const float* weight, const float* bias, int rows, int cols, float eps, float* out,
                cudaStream_t stream);

void add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream);
void add_f32_to_bf16(__nv_bfloat16* dst, const float* src, std::size_t count, cudaStream_t stream);
void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream);
void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t count, cudaStream_t stream);
void add_bias(__nv_bfloat16* y, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream);

void gelu_tanh(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void gelu_tanh(float* x, std::size_t count, cudaStream_t stream);
void gelu_exact(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void gelu_exact(float* x, std::size_t count, cudaStream_t stream);
void silu(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void silu(float* x, std::size_t count, cudaStream_t stream);
void squared_relu_tanh(__nv_bfloat16* x, std::size_t count, float clamp, cudaStream_t stream);
void squared_relu_tanh(float* x, std::size_t count, float clamp, cudaStream_t stream);
void squared_relu_tanh_to_q8_1(__nv_bfloat16* x, int rows, int cols, float clamp, int32_t* q8_qs,
                               float* q8_ds, bool needs_sum, cudaStream_t stream);
void swiglu(const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int cols, cudaStream_t stream);
void swiglu(const float* x, float* out, int rows, int cols, cudaStream_t stream);
void swiglu_split(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
                  cudaStream_t stream);
void swiglu_split(const float* gate, const float* up, float* out, std::size_t count, cudaStream_t stream);

}
