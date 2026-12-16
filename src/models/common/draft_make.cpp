#include "seppia/draft.h"

#include "core/check.h"
#include "models/common/dflash2.h"
#include "models/common/suffix_drafter.h"

#include <filesystem>
#include <memory>
#include <stdexcept>

namespace seppia::draft {

std::unique_ptr<Drafter> make(Kind kind, const Settings& settings, const gpu::Facts& facts,
                              bool use_cuda_graphs, const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights, int max_ctx_tokens,
                              Stream stream) {
    switch (kind) {
        case Kind::none:
            return nullptr;
        case Kind::dspark:
            throw std::invalid_argument(
                "draft::make: family-native drafter must be created via ModelRuntime::make_native_drafter");
        case Kind::dflash2:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "draft::make: DFlash2 requires shared target weights");
            if (dflash2::wants_hybrid_dflash2(kind, settings, model_path)) {
                return dflash2::make_hybrid_dflash2(settings, facts, use_cuda_graphs, model_path,
                                                    *shared_weights, max_ctx_tokens, stream);
            }
            return dflash2::make_dflash2(settings, facts, use_cuda_graphs, model_path,
                                         *shared_weights, max_ctx_tokens, stream);
        case Kind::mtp:
            throw std::invalid_argument("draft::make: mtp requires a model with native MTP weights");
        case Kind::suffix:
            return make_suffix_drafter(settings, max_ctx_tokens, stream);
        case Kind::hybrid:
            SEPPIA_CHECK(shared_weights != nullptr,
                         "draft::make: hybrid requires shared target weights");
            if (dflash2::wants_hybrid_dflash2(kind, settings, model_path)) {
                return dflash2::make_hybrid_dflash2(settings, facts, use_cuda_graphs, model_path,
                                                    *shared_weights, max_ctx_tokens, stream);
            }
            throw std::invalid_argument(
                "draft::make: non-DFlash2 hybrid requires ModelRuntime::make_native_drafter");
    }
    throw std::invalid_argument("draft::make: unknown drafter kind");
}

}  // namespace seppia::draft
