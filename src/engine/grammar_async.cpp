#include "engine/grammar_async.h"

#include "core/check.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace seppia::engine {
namespace {

int resolve_worker_threads(int requested_threads) noexcept {
    if (requested_threads > 0) {
        return std::min(requested_threads, k_grammar_async_max_workers);
    }
    const unsigned hw_threads = std::thread::hardware_concurrency();
    return std::clamp(static_cast<int>(hw_threads / 4u), 1, k_grammar_async_max_workers);
}

void ensure_bank_capacity(std::vector<uint32_t>& words, int stride_words) {
    const auto required = static_cast<std::size_t>(stride_words);
    if (words.size() < required) words.resize(required, 0xFFFFFFFFu);
}

bool fill_bank_bitmask(TokenConstraint* constraint, uint32_t* dst_words, int word_count,
                       int stride_words) {
    if (constraint == nullptr || dst_words == nullptr || word_count <= 0 ||
        !constraint->is_active()) {
        return false;
    }
    std::fill_n(dst_words, stride_words, 0xFFFFFFFFu);
    return constraint->fill_bitmask(dst_words, word_count);
}

}  // namespace

GrammarAsyncWorker::GrammarAsyncWorker(int max_slots, int worker_threads)
    : max_slots_(std::clamp(max_slots, 1, k_grammar_async_max_slots)),
      slots_(static_cast<std::size_t>(max_slots_)) {
    const int thread_count = resolve_worker_threads(worker_threads);
    workers_.reserve(static_cast<std::size_t>(thread_count));
    for (int i = 0; i < thread_count; ++i) {
        workers_.emplace_back([this] { worker_main(); });
    }
}

GrammarAsyncWorker::~GrammarAsyncWorker() noexcept { shutdown(); }

void GrammarAsyncWorker::prefetch(int32_t slot_id, uint64_t request_id, int seq_tokens,
                                  std::shared_ptr<TokenConstraint> constraint, int word_count,
                                  int stride_words) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots_,
                 "GrammarAsyncWorker::prefetch: slot_id out of range");
    SEPPIA_CHECK(word_count >= 0 && word_count <= k_grammar_async_max_bitmask_words &&
                     stride_words >= word_count &&
                     stride_words <= k_grammar_async_max_bitmask_words,
                 "GrammarAsyncWorker::prefetch: invalid bitmask dimensions");
    if (constraint == nullptr || word_count <= 0 || !constraint->is_active()) {
        cancel_slot(slot_id);
        return;
    }

    std::shared_ptr<TokenConstraint> dropped_constraint;
    {
        std::unique_lock lock(mu_);
        if (is_stopping_) return;
        SlotEntry& slot = slots_[static_cast<std::size_t>(slot_id)];
        done_cv_.wait(lock, [&] { return slot.state != SlotJobState::running; });
        if (is_stopping_) return;

        dropped_constraint = std::move(slot.job_constraint);
        ++slot.generation;
        const uint8_t back_bank = static_cast<uint8_t>(slot.front_bank ^ 1u);
        SlotBank& bank = slot.banks[back_bank];
        ensure_bank_capacity(bank.words, stride_words);
        bank.is_valid = false;
        bank.error = nullptr;

        slot.job_request_id = request_id;
        slot.job_seq_tokens = seq_tokens;
        slot.job_constraint = std::move(constraint);
        slot.job_word_count = word_count;
        slot.job_stride_words = stride_words;
        slot.job_bank = back_bank;
        slot.state = SlotJobState::queued;
        queue_.push_back(QueueItem{slot_id, slot.generation});
    }
    work_cv_.notify_one();
}

GrammarBitmaskView GrammarAsyncWorker::acquire(int32_t slot_id, uint64_t request_id,
                                               int seq_tokens, TokenConstraint* constraint,
                                               int word_count, int stride_words) {
    SEPPIA_CHECK(slot_id >= 0 && slot_id < max_slots_,
                 "GrammarAsyncWorker::acquire: slot_id out of range");
    SEPPIA_CHECK(word_count >= 0 && word_count <= k_grammar_async_max_bitmask_words &&
                     stride_words >= word_count &&
                     stride_words <= k_grammar_async_max_bitmask_words,
                 "GrammarAsyncWorker::acquire: invalid bitmask dimensions");

    std::shared_ptr<TokenConstraint> dropped_constraint;
    uint32_t* fallback_dst = nullptr;
    {
        std::unique_lock lock(mu_);
        SlotEntry& slot = slots_[static_cast<std::size_t>(slot_id)];
        if (slot.state == SlotJobState::queued) {
            ++slot.generation;
            dropped_constraint = std::move(slot.job_constraint);
            slot.state = SlotJobState::idle;
        } else if (slot.state == SlotJobState::running) {
            done_cv_.wait(lock, [&] { return slot.state != SlotJobState::running; });
        }

        if (slot.state == SlotJobState::ready) {
            const uint8_t ready_bank = slot.job_bank;
            SlotBank& bank = slot.banks[ready_bank];
            slot.state = SlotJobState::idle;
            const bool is_match =
                bank.is_valid && bank.request_id == request_id &&
                bank.seq_tokens == seq_tokens && bank.constraint_ptr == constraint &&
                bank.word_count == word_count && bank.stride_words == stride_words;
            if (is_match) {
                slot.front_bank = ready_bank;
                std::exception_ptr job_error = std::move(bank.error);
                bank.error = nullptr;
                const bool has_mask = bank.has_mask;
                const uint32_t* words_ptr = bank.words.data();
                lock.unlock();
                if (job_error) std::rethrow_exception(job_error);
                return GrammarBitmaskView{
                    .words = has_mask ? words_ptr : nullptr,
                    .word_count = word_count,
                    .stride_words = stride_words,
                    .has_mask = has_mask,
                    .is_async_hit = true,
                };
            }
            bank.is_valid = false;
            bank.error = nullptr;
        }

        if (constraint == nullptr || word_count <= 0) {
            return GrammarBitmaskView{};
        }
        const uint8_t next_front = static_cast<uint8_t>(slot.front_bank ^ 1u);
        slot.front_bank = next_front;
        SlotBank& bank = slot.banks[next_front];
        ensure_bank_capacity(bank.words, stride_words);
        bank.is_valid = false;
        bank.error = nullptr;
        fallback_dst = bank.words.data();
    }

    const bool has_mask = fill_bank_bitmask(constraint, fallback_dst, word_count, stride_words);
    return GrammarBitmaskView{
        .words = has_mask ? fallback_dst : nullptr,
        .word_count = word_count,
        .stride_words = stride_words,
        .has_mask = has_mask,
        .is_async_hit = false,
    };
}

void GrammarAsyncWorker::cancel_slot(int32_t slot_id) noexcept {
    if (slot_id < 0 || slot_id >= max_slots_) return;
    std::shared_ptr<TokenConstraint> dropped_constraint;
    {
        std::unique_lock lock(mu_);
        SlotEntry& slot = slots_[static_cast<std::size_t>(slot_id)];
        ++slot.generation;
        if (slot.state == SlotJobState::queued) {
            dropped_constraint = std::move(slot.job_constraint);
            slot.state = SlotJobState::idle;
        } else if (slot.state == SlotJobState::running) {
            done_cv_.wait(lock, [&] { return slot.state != SlotJobState::running; });
        } else {
            slot.state = SlotJobState::idle;
        }
        for (SlotBank& bank : slot.banks) {
            bank.is_valid = false;
            bank.error = nullptr;
        }
    }
}

void GrammarAsyncWorker::cancel_all() noexcept {
    std::vector<std::shared_ptr<TokenConstraint>> dropped_constraints;
    {
        std::unique_lock lock(mu_);
        queue_.clear();
        for (SlotEntry& slot : slots_) {
            ++slot.generation;
            if (slot.state == SlotJobState::queued) {
                if (slot.job_constraint != nullptr) {
                    dropped_constraints.push_back(std::move(slot.job_constraint));
                }
                slot.state = SlotJobState::idle;
            } else if (slot.state == SlotJobState::ready) {
                slot.state = SlotJobState::idle;
            }
            for (SlotBank& bank : slot.banks) {
                bank.is_valid = false;
                bank.error = nullptr;
            }
        }
        done_cv_.wait(lock, [&] {
            for (const SlotEntry& slot : slots_) {
                if (slot.state == SlotJobState::running) return false;
            }
            return true;
        });
    }
}

void GrammarAsyncWorker::shutdown() noexcept {
    std::vector<std::shared_ptr<TokenConstraint>> dropped_constraints;
    {
        std::unique_lock lock(mu_);
        if (is_stopping_) return;
        is_stopping_ = true;
        queue_.clear();
        for (SlotEntry& slot : slots_) {
            ++slot.generation;
            if (slot.state == SlotJobState::queued) {
                if (slot.job_constraint != nullptr) {
                    dropped_constraints.push_back(std::move(slot.job_constraint));
                }
                slot.state = SlotJobState::idle;
            } else if (slot.state == SlotJobState::ready) {
                slot.state = SlotJobState::idle;
            }
            for (SlotBank& bank : slot.banks) {
                bank.is_valid = false;
                bank.error = nullptr;
            }
        }
    }
    work_cv_.notify_all();
    for (std::thread& worker : workers_) {
        if (worker.joinable()) worker.join();
    }
    workers_.clear();
}

void GrammarAsyncWorker::worker_main() noexcept {
    for (;;) {
        int32_t slot_id = -1;
        uint64_t generation = 0;
        uint64_t request_id = 0;
        int seq_tokens = -1;
        std::shared_ptr<TokenConstraint> constraint;
        uint32_t* dst_words = nullptr;
        int word_count = 0;
        int stride_words = 0;
        uint8_t bank_index = 0;

        {
            std::unique_lock lock(mu_);
            work_cv_.wait(lock, [&] { return is_stopping_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (is_stopping_) return;
                continue;
            }
            const QueueItem item = queue_.front();
            queue_.pop_front();
            if (item.slot_id < 0 || item.slot_id >= max_slots_) continue;
            SlotEntry& slot = slots_[static_cast<std::size_t>(item.slot_id)];
            if (slot.state != SlotJobState::queued || slot.generation != item.generation) continue;

            slot.state = SlotJobState::running;
            slot_id = item.slot_id;
            generation = item.generation;
            request_id = slot.job_request_id;
            seq_tokens = slot.job_seq_tokens;
            constraint = std::move(slot.job_constraint);
            word_count = slot.job_word_count;
            stride_words = slot.job_stride_words;
            bank_index = slot.job_bank;
            dst_words = slot.banks[bank_index].words.data();
        }

        bool has_mask = false;
        std::exception_ptr error;
        try {
            has_mask = fill_bank_bitmask(constraint.get(), dst_words, word_count, stride_words);
        } catch (...) {
            error = std::current_exception();
        }

        const TokenConstraint* const constraint_ptr = constraint.get();
        {
            std::lock_guard lock(mu_);
            SlotEntry& slot = slots_[static_cast<std::size_t>(slot_id)];
            SlotBank& bank = slot.banks[bank_index];
            if (slot.generation == generation && !is_stopping_) {
                bank.request_id = request_id;
                bank.seq_tokens = seq_tokens;
                bank.constraint_ptr = constraint_ptr;
                bank.word_count = word_count;
                bank.stride_words = stride_words;
                bank.has_mask = has_mask;
                bank.error = std::move(error);
                bank.is_valid = true;
                slot.state = SlotJobState::ready;
            } else {
                bank.is_valid = false;
                bank.error = nullptr;
                slot.state = SlotJobState::idle;
            }
        }
        done_cv_.notify_all();
    }
}

}  // namespace seppia::engine
