#include "kernels/common/arch.cuh"

#if defined(__CUDA_ARCH__) && !SEPPIA_HAS_SM120_FAMILY
#error "qsa_select_120a.cu requires sm_120a, sm_121a, or sm_120f"
#endif

#define SEPPIA_QSA_U16_NS sm120a
#include "kernels/attn/qsa_prefill_u16.cuh"

namespace seppia::kernels::attn::detail {

void launch_qsa_prefill_u16_120a(const QsaIndexSelect& args, int max_blocks, int grid_blocks,
                                 int top_blocks, int bpp_shift, int bpp_mask, cudaStream_t stream) {
    sm120a::launch_qsa_prefill_u16_impl(args, max_blocks, grid_blocks, top_blocks, bpp_shift,
                                        bpp_mask, stream);
}

}  // namespace seppia::kernels::attn::detail
