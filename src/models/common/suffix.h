#pragma once

#include "core/os.h"
#include "seppia/draft.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::draft {

inline constexpr int k_suffix_max_tokens = 7;
inline constexpr int k_suffix_wide_max_tokens = 127;
inline constexpr int k_suffix_aimd_min_tokens = 8;
inline constexpr int k_suffix_aimd_init_tokens = 16;
inline constexpr int k_suffix_max_match = 64;
inline constexpr int k_suffix_buckets = 65536;
inline constexpr int k_suffix_max_probe = 64;
inline constexpr int k_suffix_hist_cap = 524288;
inline constexpr int k_slot_suffix_hist_tokens = 32768;
inline constexpr uint32_t k_suffix_corpus_version = 1;
inline constexpr uint32_t k_suffix_endian_tag = 0x01020304u;
inline constexpr int32_t k_suffix_placeholder_sentinel = std::numeric_limits<int32_t>::max();

struct SuffixWideMatch {
    int count = 0;
    int match_len = 0;
    bool from_corpus = false;
    int support = 0;
    int total_ties = 0;

    constexpr bool is_strong() const noexcept {
        return count > 0 && (from_corpus ? (match_len >= 8) : (match_len >= 7));
    }

    constexpr bool is_strong_wide(int aimd_window = k_suffix_aimd_min_tokens) const noexcept {
        if (count < k_suffix_aimd_min_tokens) return false;
        if (from_corpus) return match_len >= 10;
        return match_len >= 10 || (match_len >= 8 && count >= 16) ||
               (aimd_window >= 16 && match_len >= 6);
    }

    constexpr bool is_d1_candidate(int min_tokens = 2) const noexcept {
        if (count < min_tokens) return false;
        const int min_len = from_corpus ? 5 : 3;
        if (match_len < min_len) return false;
        return total_ties <= 1 || support * 2 >= total_ties;
    }
};

struct SuffixMatch : SuffixWideMatch {
    int32_t tokens[k_suffix_max_tokens] = {};
};

static_assert(std::is_trivially_copyable_v<SuffixWideMatch>);
static_assert(!std::is_polymorphic_v<SuffixWideMatch>);
static_assert(std::is_trivially_copyable_v<SuffixMatch>);
static_assert(!std::is_polymorphic_v<SuffixMatch>);

class SuffixAimd {
  public:
    constexpr void reset() noexcept { window_tokens_ = k_suffix_aimd_init_tokens; }
    constexpr int window_tokens() const noexcept { return window_tokens_; }

    constexpr void on_round(int proposed_tokens, int accepted_tokens) noexcept {
        if (proposed_tokens < k_suffix_aimd_min_tokens) return;
        const int64_t prop = proposed_tokens;
        const int64_t acc = std::clamp(accepted_tokens, 0, proposed_tokens);
        if (acc * 4 >= prop * 3) {
            window_tokens_ = std::min(k_suffix_wide_max_tokens, window_tokens_ * 2);
        } else if (acc * 2 < prop) {
            window_tokens_ = std::max(k_suffix_aimd_min_tokens, window_tokens_ / 2);
        }
    }

  private:
    int window_tokens_ = k_suffix_aimd_init_tokens;
};

static_assert(std::is_trivially_copyable_v<SuffixAimd>);
static_assert(!std::is_polymorphic_v<SuffixAimd>);

struct SuffixCorpusHeader {
    char magic[8] = {'S', 'E', 'P', 'S', 'U', 'F', '0', '1'};
    uint32_t version = k_suffix_corpus_version;
    uint32_t endian_tag = k_suffix_endian_tag;
    uint32_t flags = 0;
    uint32_t max_depth = k_suffix_max_match;
    uint64_t num_tokens = 0;
    uint64_t num_entries = 0;
    uint64_t tokens_offset = 64;
    uint64_t sa_offset = 64;
    uint64_t reserved = 0;
};

static_assert(sizeof(SuffixCorpusHeader) == 64);

class SuffixIndex {
  public:
    explicit SuffixIndex(int cap_tokens = k_suffix_hist_cap,
                         int32_t placeholder_id = k_suffix_placeholder_sentinel);

    void load_corpus(const std::filesystem::path& path);
    void share_corpus_from(const SuffixIndex& other) noexcept;
    bool has_corpus() const noexcept { return corpus_entries_ > 0; }
    uint64_t corpus_fingerprint() const noexcept { return corpus_fp_; }

    void reset() noexcept;
    void append(int start_pos, std::span<const int32_t> tokens);
    void save_checkpoint();
    void restore_checkpoint();

    std::size_t size() const noexcept { return hist_.size(); }
    std::size_t capacity() const noexcept { return hist_.capacity(); }
    int origin_pos() const noexcept { return origin_pos_; }

    SuffixMatch lookup(int max_tokens = k_suffix_max_tokens) const noexcept;
    SuffixMatch lookup(std::span<const int32_t> context,
                       int max_tokens = k_suffix_max_tokens) const noexcept;
    SuffixWideMatch lookup_wide(std::span<int32_t> out_tokens) const noexcept;
    SuffixWideMatch lookup_wide(std::span<const int32_t> context,
                                std::span<int32_t> out_tokens) const noexcept;

    static void build_corpus_file(const std::filesystem::path& out_path,
                                  std::span<const int32_t> tokens);

  private:
    void bump_gen() noexcept;
    void index_pos(int idx) noexcept;
    void rebuild_index() noexcept;
    SuffixWideMatch lookup_tier1(std::span<const int32_t> ctx,
                                 std::span<int32_t> out_tokens) const noexcept;
    SuffixWideMatch lookup_tier2(std::span<const int32_t> ctx,
                                 std::span<int32_t> out_tokens) const noexcept;

    int cap_tokens_ = k_suffix_hist_cap;
    int32_t placeholder_id_ = k_suffix_placeholder_sentinel;
    int origin_pos_ = 0;
    uint32_t gen_ = 1;
    std::vector<int32_t> hist_;
    std::vector<int32_t> prev_;
    std::vector<int32_t> head_;
    std::vector<uint32_t> head_gen_;
    std::vector<int32_t> ckpt_hist_;
    int ckpt_origin_pos_ = 0;

    os::MappedFile corpus_file_;
    const int32_t* corpus_tokens_ = nullptr;
    const uint32_t* corpus_sa_ = nullptr;
    uint64_t corpus_tokens_n_ = 0;
    uint64_t corpus_entries_ = 0;
    uint64_t corpus_fp_ = 0;
};

class SuffixSlotPool {
  public:
    explicit SuffixSlotPool(int32_t placeholder_id = k_suffix_placeholder_sentinel) noexcept
        : placeholder_id_(placeholder_id) {}

    int init(int requested_slots, const SuffixIndex* corpus_owner = nullptr);
    int slot_count() const noexcept { return static_cast<int>(slots_.size()); }
    void reset_slot(int32_t slot_id) noexcept;
    void observe_slot(int32_t slot_id, int start_pos, std::span<const int32_t> tokens);
    void propose_slots(std::span<const ProposeSlot> reqs, std::span<int32_t> out_tokens,
                       std::span<float> out_confs, std::span<int32_t> out_counts,
                       int slot_stride_tokens) const noexcept;
    std::size_t slot_capacity(int32_t slot_id) const noexcept;

  private:
    int32_t placeholder_id_ = k_suffix_placeholder_sentinel;
    std::vector<SuffixIndex> slots_;
};

constexpr int32_t sanitize_token_id(int32_t token_id, int32_t placeholder_id) noexcept {
    return token_id < 0 ? placeholder_id : token_id;
}

inline bool has_negative_tokens(std::span<const int32_t> tokens) noexcept {
    for (int32_t id : tokens) {
        if (id < 0) return true;
    }
    return false;
}

inline void sanitize_tokens(std::span<const int32_t> src, std::vector<int32_t>& dst,
                            int32_t placeholder_id) {
    dst.resize(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = sanitize_token_id(src[i], placeholder_id);
    }
}

constexpr int wide_max_tokens(bool max_tokens_explicit, int max_tokens) noexcept {
    if (!max_tokens_explicit) return k_suffix_wide_max_tokens;
    return std::min(max_tokens, k_suffix_wide_max_tokens);
}

inline int lookup_wide_suffix(const SuffixIndex& suffix, const SuffixAimd& aimd, int max_tokens,
                              std::span<int32_t> out_tokens, float temperature) noexcept {
    if (temperature > 0.0f || max_tokens < k_suffix_aimd_min_tokens) return 0;
    const int base_win = aimd.window_tokens();
    const int fast_win = std::min(max_tokens, std::max(base_win, 32));
    const int probe_cap = static_cast<int>(
        std::min<std::size_t>(out_tokens.size(), static_cast<std::size_t>(fast_win)));
    if (probe_cap < k_suffix_aimd_min_tokens) return 0;
    const SuffixWideMatch m =
        suffix.lookup_wide(out_tokens.first(static_cast<std::size_t>(probe_cap)));
    if (!m.is_strong_wide(base_win) || m.count < k_suffix_aimd_min_tokens) return 0;
    const int eff_win =
        (!m.from_corpus && m.match_len >= 8 && m.count >= 32) ? fast_win : base_win;
    const int cap = std::min(probe_cap, std::min(max_tokens, eff_win));
    return std::min(m.count, cap);
}

constexpr Proposal bind_verify_proposal(const Proposal& prop, const int32_t* dev_draft_tokens,
                                        int draft_tokens, bool from_host_suffix) noexcept {
    Proposal out = from_host_suffix ? Proposal{} : prop;
    out.tokens_dev = dev_draft_tokens;
    out.max_tokens = draft_tokens;
    out.host_count = draft_tokens;
    out.count_dev = nullptr;
    return out;
}

}
