#include "kernels/attn/mla.h"

#include "core/check.h"

namespace seppia::kernels::attn::mla {

void dual_branch_prefill(const DualBranchArgs& args, Stream stream) {
    SEPPIA_CHECK(args.batch >= 0, "mla::dual_branch_prefill: negative batch");
    if (args.batch == 0) return;
    dual_branch_decode(args, stream);
}

}  // namespace seppia::kernels::attn::mla
