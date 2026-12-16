#pragma once

#include "models/common/batch.h"
#include "seppia/engine.h"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace seppia::engine {

inline constexpr int k_grammar_async_max_slots = models::k_max_active_slots;
inline constexpr int k_grammar_async_max_workers = 4;
inline constexpr int k_grammar_async_max_bitmask_words = 1 << 20;

struct GrammarBitmaskView {
    const uint32_t* words = nullptr;
    int word_count = 0;
    int stride_words = 0;
    bool has_mask = false;
    bool is_async_hit = false;
};

static_assert(std::is_trivially_copyable_v<GrammarBitmaskView>);
static_assert(!std::is_polymorphic_v<GrammarBitmaskView>);

class GrammarAsyncWorker {
  public:
    explicit GrammarAsyncWorker(int max_slots = k_grammar_async_max_slots,
                                int worker_threads = 0);
    ~GrammarAsyncWorker() noexcept;

    GrammarAsyncWorker(const GrammarAsyncWorker&) = delete;
    GrammarAsyncWorker& operator=(const GrammarAsyncWorker&) = delete;
    GrammarAsyncWorker(GrammarAsyncWorker&&) = delete;
    GrammarAsyncWorker& operator=(GrammarAsyncWorker&&) = delete;

    void prefetch(int32_t slot_id, uint64_t request_id, int seq_tokens,
                  std::shared_ptr<TokenConstraint> constraint, int word_count,
                  int stride_words);

    GrammarBitmaskView acquire(int32_t slot_id, uint64_t request_id, int seq_tokens,
                               TokenConstraint* constraint, int word_count,
                               int stride_words);

    void cancel_slot(int32_t slot_id) noexcept;
    void cancel_all() noexcept;
    void shutdown() noexcept;

    int max_slots() const noexcept { return max_slots_; }
    int worker_count() const noexcept { return static_cast<int>(workers_.size()); }

  private:
    enum class SlotJobState : uint8_t {
        idle = 0,
        queued,
        running,
        ready,
    };

    struct SlotBank {
        std::vector<uint32_t> words;
        uint64_t request_id = 0;
        int seq_tokens = -1;
        const TokenConstraint* constraint_ptr = nullptr;
        int word_count = 0;
        int stride_words = 0;
        bool has_mask = false;
        bool is_valid = false;
        std::exception_ptr error;
    };

    struct SlotEntry {
        std::array<SlotBank, 2> banks{};
        uint8_t front_bank = 0;
        SlotJobState state = SlotJobState::idle;
        uint64_t generation = 0;

        uint64_t job_request_id = 0;
        int job_seq_tokens = -1;
        std::shared_ptr<TokenConstraint> job_constraint;
        int job_word_count = 0;
        int job_stride_words = 0;
        uint8_t job_bank = 1;
    };

    struct QueueItem {
        int32_t slot_id = -1;
        uint64_t generation = 0;
    };

    void worker_main() noexcept;

    int max_slots_ = 0;
    mutable std::mutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    bool is_stopping_ = false;
    std::vector<SlotEntry> slots_;
    std::deque<QueueItem> queue_;
    std::vector<std::thread> workers_;
};

}  // namespace seppia::engine
