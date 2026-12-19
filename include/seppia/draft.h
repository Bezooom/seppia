#pragma once

#include "seppia/gpu_facts.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::draft {

enum class Kind : uint8_t {
    none,
    dspark,
    dflash2,
    mtp,
    suffix,
    hybrid,
};

inline constexpr auto k_kind_names = seppia_to_array<std::pair<std::string_view, Kind>>({
    {"none", Kind::none},
    {"dspark", Kind::dspark},
    {"dflash2", Kind::dflash2},
    {"mtp", Kind::mtp},
    {"suffix", Kind::suffix},
    {"hybrid", Kind::hybrid},
});

enum class Mode : uint8_t {
    distribution,
    greedy_only,
};

enum class Source : uint8_t {
    none = 0,
    suffix = 1,
    neural = 2,
};

struct SlotCaps {
    int max_neural_slots = 0;
    int max_suffix_slots = 0;
    std::size_t neural_slot_bytes = 0;

    constexpr int max_slots() const noexcept {
        return max_neural_slots > max_suffix_slots ? max_neural_slots : max_suffix_slots;
    }
};
static_assert(std::is_trivially_copyable_v<SlotCaps>);
static_assert(!std::is_polymorphic_v<SlotCaps>);

struct ProposeSlot {
    int32_t slot_id = -1;
    int32_t anchor_token_id = 0;
    int32_t token_pos = 0;
    int32_t max_draft_tokens = 0;
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float softcap = 0.0f;
    uint64_t rng_seed = 0;
    uint64_t rng_counter = 0;
    bool has_gumbel_coupling = false;
    bool want_tree = false;
};
static_assert(std::is_trivially_copyable_v<ProposeSlot>);
static_assert(!std::is_polymorphic_v<ProposeSlot>);

struct ObserveSlot {
    int32_t slot_id = -1;
    int32_t start_pos = 0;
    int32_t offset_rows = 0;
    int32_t accepted_tokens = 0;
    bool has_tree_path = false;
    std::array<int8_t, 8> tree_path{};
};
static_assert(std::is_trivially_copyable_v<ObserveSlot>);
static_assert(!std::is_polymorphic_v<ObserveSlot>);

inline constexpr int k_max_handle_slots = 16;

struct BatchProposeHandle {
    int32_t slot_count = 0;
    int32_t max_draft_tokens = 0;
    bool pending = false;
    bool has_slot_trees = false;
    int32_t tree_nodes = 0;
    const int32_t* draft_tokens_dev = nullptr;
    const void* slot_trees_dev = nullptr;
    int32_t draft_stride_tokens = 0;
    std::array<int8_t, k_max_handle_slots> request_to_batch_idx{};
};
static_assert(std::is_trivially_copyable_v<BatchProposeHandle>);
static_assert(!std::is_polymorphic_v<BatchProposeHandle>);

struct Settings {
    float min_confidence = 0.8f;
    bool min_confidence_explicit = false;
    std::optional<std::filesystem::path> weights_path;
    std::optional<std::filesystem::path> shortlist_path;
    std::optional<std::filesystem::path> suffix_corpus_path;
    int max_tokens = 7;
    bool max_tokens_explicit = false;
    weights::DenseFormat weight_format = weights::DenseFormat::bf16;
    std::optional<bool> host_codebooks;
    bool has_dflash2_suffix = true;
    int max_active_experts = 0;
    std::optional<std::filesystem::path> expert_profile_path;
    std::size_t vram_reserve_bytes = 0;
};

struct TreeDraftMeta {
    float exp_tokens_5 = 0.0f;
    float exp_tokens_8 = 0.0f;
    float exp_spine = 0.0f;
    float depth7_prob = 0.0f;
    int32_t spine_len = 0;
    int32_t spine_tokens[8]{};
};
static_assert(std::is_trivially_copyable_v<TreeDraftMeta>);
static_assert(!std::is_polymorphic_v<TreeDraftMeta>);

struct Proposal {
    Mode mode = Mode::greedy_only;
    const int32_t* tokens_dev = nullptr;
    const float* logits_dev = nullptr;
    const float* confidences_dev = nullptr;
    const int32_t* count_dev = nullptr;
    int logits_stride_elems = 0;
    int max_tokens = 0;
    int host_count = -1;
    const int32_t* sparse_ids_dev = nullptr;
    const float* sparse_probs_dev = nullptr;
    int sparse_stride_elems = 0;
    int sparse_k_elems = 0;
    const void* tree_spec_dev = nullptr;
    const void* tree_spec_5_dev = nullptr;
    const TreeDraftMeta* tree_meta_dev = nullptr;
};

struct SharedWeights {
    weights::Dense embed{};
    const float* embed_norm_dev = nullptr;
    weights::Dense unembed{};
    int valid_vocab_size = 0;
    int32_t image_placeholder_token_id = 0;
    bool embed_on_host = false;
};

inline constexpr int k_max_round_widths = 4;

struct RoundBinding {
    const uint16_t* taps_bf16[k_max_round_widths] = {};
    int widths[k_max_round_widths] = {};
    int num_widths = 0;
    const int32_t* width_dev = nullptr;
    const int32_t* accepted_dev = nullptr;
    const int32_t* next_greedy_dev = nullptr;
    const int32_t* next_sampled_dev = nullptr;
};

struct GraphStepIo {
    const uint16_t* taps_bf16_dev = nullptr;
    const int32_t* anchor_token_dev = nullptr;
    const int32_t* accepted_count_dev = nullptr;
    const int64_t* commit_start_pos_dev = nullptr;
    const int64_t* next_pos_dev = nullptr;
    const void* tree_commit_dev = nullptr;
    int max_rows = 0;
    int active_slots = 1;
    bool tree_mode = false;
    bool use_preprojected_ctx = false;
    bool skip_draft = false;
};
static_assert(std::is_trivially_copyable_v<GraphStepIo>);
static_assert(!std::is_polymorphic_v<GraphStepIo>);

class Drafter {
  public:
    virtual ~Drafter() = default;

    virtual Kind kind() const noexcept = 0;
    virtual std::string_view display_name() const noexcept { return {}; }
    virtual bool has_taps() const noexcept = 0;
    virtual std::span<const int> requested_tap_layers() const noexcept { return {}; }
    virtual int last_tap_layer() const noexcept { return -1; }
    virtual bool supports_bg_context_proj(int /*rows*/) const noexcept { return false; }
    virtual void emit_graph_context_proj(const uint16_t* /*taps_dev*/, int /*rows*/,
                                         Stream /*bg_stream*/) {}
    virtual void note_context_preprojected(const uint16_t* /*taps_dev*/, int /*rows*/,
                                           std::span<const int16_t> /*row_indices*/ = {}) noexcept {}
    virtual bool emit_graph_draft_step(const GraphStepIo& /*io*/, Stream /*stream*/) {
        return false;
    }
    virtual int max_tokens() const noexcept = 0;
    virtual uint64_t fingerprint_hash() const noexcept = 0;
    virtual Proposal proposal_buffers() const noexcept = 0;

    virtual void set_sampling(int32_t /*top_k*/, float /*top_p*/) noexcept {}
    virtual bool supports_tree_mode() const noexcept { return false; }
    virtual void set_tree_mode(bool /*enabled*/, float /*tree_temp*/, float /*depth_decay*/,
                               int /*max_width*/) noexcept {}
    virtual void set_suffix_hint(int /*match_len*/,
                                 std::span<const int32_t> /*tokens*/) noexcept {}
    virtual bool supports_device_overlap() const noexcept { return false; }
    virtual const void* native_tree_proposal_dev() const noexcept { return nullptr; }
    virtual bool native_tree_enabled_at(int /*pos*/) const noexcept { return false; }
    virtual bool has_round_binding(const RoundBinding& /*in*/) const noexcept { return false; }
    virtual void bind_round(const RoundBinding& /*in*/, Stream /*stream*/) {}
    virtual Proposal advance_device(int /*round_start_pos*/, Stream /*stream*/) { return {}; }
    virtual void finish_overlapped(std::span<const int32_t> /*tokens*/, int /*committed_rows*/,
                                   Stream /*stream*/) {}
    virtual void reset(Stream stream) = 0;

    virtual void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                             int start_token_pos, Stream stream) = 0;

    virtual Proposal propose(int32_t anchor_token, int token_pos, float temperature,
                             uint64_t seed, Stream stream) = 0;

    virtual Proposal advance(std::span<const int32_t> verified_tokens,
                             const int32_t* verified_tokens_dev,
                             const uint16_t* verified_taps_bf16_dev,
                             int first_verified_pos, float temperature,
                             uint64_t seed, Stream stream) = 0;

    virtual void finish_round(std::span<const int32_t> accepted_tokens,
                              const int32_t* accepted_tokens_dev,
                              const uint16_t* verified_taps_bf16_dev,
                              int first_accepted_pos, Stream stream) = 0;

    virtual int wide_draft_tokens(std::span<int32_t>, float) const noexcept { return 0; }
    virtual void on_wide_round(int, int) noexcept {}
    virtual int cascade_draft_tokens(int32_t /*anchor_token*/, int /*base_pos*/,
                                     int /*rope_offset*/, float /*temperature*/, uint64_t /*seed*/,
                                     std::span<int32_t> /*out_tokens*/,
                                     std::span<float> /*out_confs*/, Stream /*stream*/) {
        return 0;
    }

    virtual SlotCaps slot_caps() const noexcept { return {}; }
    virtual void init_slots(int /*neural_slots*/, int /*suffix_slots*/, Stream /*stream*/) {}
    virtual void warm_slots(std::span<const int> /*slot_counts*/, int /*verify_row_cap*/,
                            Stream /*stream*/, std::size_t /*vram_floor_bytes*/ = 0) {}
    virtual void reset_slot(int32_t /*slot_id*/, Stream /*stream*/) {}
    virtual void retain_slot_prefix(int32_t /*slot_id*/, int /*prefix_tokens*/, Stream /*stream*/) {}
    virtual void observe_slot(int32_t /*slot_id*/, int /*start_pos*/,
                              std::span<const int32_t> /*tokens*/,
                              const uint16_t* /*taps_bf16_dev*/ = nullptr,
                              Stream /*stream*/ = nullptr) {}
    virtual void observe_slots(std::span<const ObserveSlot> slots,
                               std::span<const int32_t> accepted_token_ids,
                               const uint16_t* taps_bf16_dev, int tap_row_stride_elems,
                               Stream stream) {
        for (const ObserveSlot& s : slots) {
            if (s.slot_id < 0 || s.accepted_tokens <= 0) continue;
            const std::size_t off = static_cast<std::size_t>(s.offset_rows);
            const std::size_t cnt = static_cast<std::size_t>(s.accepted_tokens);
            if (off + cnt > accepted_token_ids.size()) continue;
            const uint16_t* slot_taps =
                (taps_bf16_dev != nullptr && tap_row_stride_elems > 0)
                    ? taps_bf16_dev + static_cast<std::size_t>(s.offset_rows) *
                                          static_cast<std::size_t>(tap_row_stride_elems)
                    : nullptr;
            observe_slot(s.slot_id, s.start_pos, accepted_token_ids.subspan(off, cnt), slot_taps,
                         stream);
        }
    }
    virtual BatchProposeHandle propose_slots_begin(Source /*source*/,
                                                   std::span<const ProposeSlot> /*slots*/,
                                                   int /*verify_row_cap*/, Stream /*stream*/) {
        return {};
    }
    virtual void propose_slots_end(const BatchProposeHandle& /*handle*/,
                                   std::span<int32_t> /*out_tokens*/,
                                   std::span<float> /*out_confs*/,
                                   std::span<int32_t> out_counts, int /*slot_stride_tokens*/,
                                   Stream /*stream*/) {
        for (int32_t& c : out_counts) c = 0;
    }
    virtual void consume_pending_device_draft(const BatchProposeHandle& /*handle*/,
                                              Stream /*stream*/) {}
    virtual void propose_slots(Source source, std::span<const ProposeSlot> slots,
                               std::span<int32_t> out_tokens, std::span<float> out_confs,
                               std::span<int32_t> out_counts, int slot_stride_tokens,
                               Stream stream) {
        const BatchProposeHandle h = propose_slots_begin(source, slots, 0, stream);
        if (h.pending) {
            propose_slots_end(h, out_tokens, out_confs, out_counts, slot_stride_tokens, stream);
        } else {
            for (int32_t& c : out_counts) c = 0;
        }
    }

    virtual void save_checkpoint(Stream stream) = 0;
    virtual void restore_checkpoint(Stream stream) = 0;
    virtual std::vector<ConstDeviceSpan> checkpoint_read_spans() const = 0;
    virtual std::vector<DeviceSpan> checkpoint_write_spans() = 0;
    virtual std::span<const int32_t> context_tokens() const noexcept = 0;
    virtual bool can_adopt_checkpoint(std::span<const int32_t> ctx_tokens) const noexcept {
        (void)ctx_tokens;
        return true;
    }
    virtual bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) = 0;

    virtual bool sleep_to_ram(std::size_t /*ram_floor_bytes*/) { return false; }
    virtual bool wake_from_ram() { return false; }
    virtual void clear_caches() {}
    virtual std::size_t workspace_bytes() const noexcept { return 0; }
};

constexpr std::string_view name_of(Kind kind) noexcept { return lookup_name(k_kind_names, kind); }
constexpr std::optional<Kind> parse(std::string_view s) noexcept { return lookup_value(k_kind_names, s); }

std::unique_ptr<Drafter> make(Kind kind, const Settings& settings,
                              const gpu::Facts& facts, bool use_cuda_graphs,
                              const std::filesystem::path& model_path,
                              const SharedWeights* shared_weights,
                              int max_ctx_tokens, Stream stream);

}  // namespace seppia::draft
