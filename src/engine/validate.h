#pragma once

#include "seppia/engine.h"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace seppia::models {
class ModelRuntime;
}

namespace seppia::validate {

struct BatchVerifyRow {
    int slot = 0;
    int round = 0;
    int step_index = 0;
    std::vector<float> logits;
};

class LogitsSession {
  public:
    explicit LogitsSession(const Options& options, bool enable_multi_shape = false);
    ~LogitsSession() noexcept;

    LogitsSession(const LogitsSession&) = delete;
    LogitsSession& operator=(const LogitsSession&) = delete;

    int max_ctx_tokens() const noexcept;
    int vocab_size() const noexcept;
    bool supports_verify_width(int width) const noexcept;
    bool supports_batch_verify(int min_slots = 4, int min_verify_rows = 20) const noexcept;

    std::vector<float> prefill_logits(std::span<const int32_t> ids);
    std::vector<float> decode_logits(int32_t token, int pos);
    std::vector<std::vector<float>> verify_width_logits(std::span<const int32_t> prompt,
                                                        std::span<const int32_t> decode_tokens,
                                                        int width);
    std::vector<BatchVerifyRow> verify_batch_rounds_logits(std::span<const int32_t> prompt,
                                                           std::span<const int32_t> decode_tokens,
                                                           int slots = 4, int rows_per_slot = 5,
                                                           int rounds = 2);

  private:
    std::unique_ptr<models::ModelRuntime> runtime_;
    bool batch_verify_enabled_ = false;
    int batch_max_slots_ = 1;
    int batch_max_verify_rows_ = 0;
    int page_tokens_ = 16;
    int reserved_kv_pages_ = 0;
};

}  // namespace seppia::validate
