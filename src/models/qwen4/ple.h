#pragma once

#include "core/checkpoint.h"
#include "models/common/host_table.h"
#include "models/qwen4/arch.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models::qwen4 {

struct PleParams {
    int layer_idx = k_ple_layer;
    int ngram_size = k_ple_ngram_size;
    int heads_per_ngram = k_ple_heads_per_ngram;
    int n_heads = k_ple_n_heads;
    int head_dim = k_ple_head_dim;
    int embed_dim = k_ple_embed_dim;
    int conv_k = k_ple_conv_k;
    int eos_token_id = 248044;
    int image_token_id = 248056;
    std::array<uint64_t, k_max_ple_ngram> multipliers{};
    std::array<uint32_t, k_max_ple_heads> head_vocab_sizes{};
    std::array<uint32_t, k_max_ple_heads> head_offsets{};
    uint64_t total_rows = 0;

    static PleParams from_config(const ModelConfig& cfg, uint64_t seed = 42, int ple_index = 0);
    static PleParams from_bundle(const ModelConfig& cfg, const checkpoint::Bundle& bundle);
};

void hash_tokens(const PleParams& params, std::span<const int32_t> tokens,
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows) noexcept;

std::size_t storage_row_bytes(weights::Storage storage, int cols);

using PleIoMode = HostTableIoMode;
using PleCacheStats = HostTableCacheStats;

PleIoMode select_ple_host_io_mode(std::size_t table_bytes) noexcept;
std::size_t select_ple_cache_bytes(std::size_t table_bytes,
                                   std::optional<std::size_t> requested);

class PleHostTable {
  public:
    PleHostTable() noexcept = default;
    ~PleHostTable() noexcept = default;
    PleHostTable(const PleHostTable&) = delete;
    PleHostTable& operator=(const PleHostTable&) = delete;
    PleHostTable(PleHostTable&&) noexcept = default;
    PleHostTable& operator=(PleHostTable&&) noexcept = default;

    bool load_from_bundle(const PleParams& params, const checkpoint::Bundle& bundle,
                          bool auto_prefault = true);

    bool loaded() const noexcept { return table_.loaded(); }
    bool is_single_shard() const noexcept { return table_.is_single_shard(); }
    PleIoMode io_mode() const noexcept { return table_.io_mode(); }
    bool is_unbuffered_direct() const noexcept { return table_.is_unbuffered_direct(); }
    std::size_t total_bytes() const noexcept { return table_.total_bytes(); }
    void copy_all_shards_to(std::byte* dst) { table_.copy_all_shards_to(dst); }
    void adopt_external_contiguous(const std::byte* data) noexcept {
        table_.adopt_external_contiguous(data);
    }
    bool enable_direct_io(std::size_t cache_bytes = 0) noexcept {
        return table_.enable_direct_io(cache_bytes, "ple_cache_alloc_failed");
    }
    bool has_ram_cache() const noexcept { return table_.has_ram_cache(); }
    std::size_t ram_cache_bytes() const noexcept { return table_.ram_cache_bytes(); }
    std::size_t ram_cache_slots() const noexcept { return table_.ram_cache_slots(); }
    PleCacheStats cache_stats() const noexcept { return table_.cache_stats(); }
    void start_prefault();
    const PleParams& params() const noexcept { return params_; }
    weights::Storage storage() const noexcept { return storage_; }
    float fp8_scale() const noexcept { return fp8_scale_; }
    std::size_t row_bytes() const noexcept { return table_.row_bytes(); }
    uint64_t total_rows() const noexcept { return table_.total_rows(); }
    bool prefault_done() const noexcept { return table_.prefault_done(); }
    std::size_t prefaulted_bytes() const noexcept { return table_.prefaulted_bytes(); }
    void stop_prefault() noexcept { table_.stop_prefault(); }
    const HostTable& host_table() const noexcept { return table_; }

    void gather_rows_raw(std::span<const int32_t> row_ids, std::byte* dst) const {
        table_.gather_rows_raw(row_ids, dst);
    }

  private:
    PleParams params_{};
    weights::Storage storage_ = weights::Storage::bf16;
    float fp8_scale_ = 1.0f;
    HostTable table_;
};

struct PlePrefetchJob {
    int slot = 0;
    const PleHostTable* table = nullptr;
    std::vector<int32_t> row_ids;
    std::byte* host_dst = nullptr;
    std::function<void()> before_gather;
    std::function<void()> after_gather;
};

class PlePrefetchWorker {
  public:
    PlePrefetchWorker() = default;
    ~PlePrefetchWorker() noexcept = default;
    PlePrefetchWorker(const PlePrefetchWorker&) = delete;
    PlePrefetchWorker& operator=(const PlePrefetchWorker&) = delete;

    void submit(PlePrefetchJob job) {
        worker_.submit(HostTablePrefetchJob{
            .slot = job.slot,
            .table = job.table != nullptr ? &job.table->host_table() : nullptr,
            .row_ids = std::move(job.row_ids),
            .host_dst = job.host_dst,
            .before_gather = std::move(job.before_gather),
            .after_gather = std::move(job.after_gather),
        });
    }
    void wait_slot(int slot) { worker_.wait_slot(slot); }
    void cancel_pending() { worker_.cancel_pending(); }
    void drain() { worker_.drain(); }
    void cancel_noexcept() noexcept { worker_.cancel_noexcept(); }
    void shutdown() noexcept { worker_.shutdown(); }

  private:
    HostTablePrefetchWorker worker_;
};

}  // namespace seppia::models::qwen4
