#include "models/common/expert_tier_policy.h"

#include "core/os.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace seppia::models {
namespace {

constexpr std::array<uint8_t, 8> k_profile_magic = {'S', 'E', 'P', 'E', 'U', 'P', '0', '1'};
constexpr uint32_t k_profile_version = 1;

uint32_t crc32_ieee(std::span<const std::byte> data) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (const std::byte b : data) {
        crc ^= static_cast<uint32_t>(std::to_integer<uint8_t>(b));
        for (int bit = 0; bit < 8; ++bit) {
            const uint32_t mask = (crc & 1u) ? 0xFFFFFFFFu : 0u;
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

void append_u32_le(std::vector<std::byte>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFu));
    }
}

void append_u64_le(std::vector<std::byte>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFu));
    }
}

void append_f32_le(std::vector<std::byte>& out, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    append_u32_le(out, bits);
}

bool read_u32_le(std::span<const std::byte> buf, std::size_t& off, uint32_t& out) noexcept {
    if (buf.size() - off < 4) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        v |= static_cast<uint32_t>(std::to_integer<uint8_t>(buf[off + static_cast<std::size_t>(i)]))
             << (i * 8);
    }
    off += 4;
    out = v;
    return true;
}

bool read_u64_le(std::span<const std::byte> buf, std::size_t& off, uint64_t& out) noexcept {
    if (buf.size() - off < 8) return false;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(std::to_integer<uint8_t>(buf[off + static_cast<std::size_t>(i)]))
             << (i * 8);
    }
    off += 8;
    out = v;
    return true;
}

bool read_f32_le(std::span<const std::byte> buf, std::size_t& off, float& out) noexcept {
    uint32_t bits = 0;
    if (!read_u32_le(buf, off, bits)) return false;
    std::memcpy(&out, &bits, sizeof(out));
    return true;
}

class FileWriteGuard {
  public:
    FileWriteGuard(std::filesystem::path tmp_path, std::FILE* fp) noexcept
        : tmp_path_(std::move(tmp_path)), fp_(fp) {}

    ~FileWriteGuard() noexcept {
        if (fp_ != nullptr) {
            std::fclose(fp_);
            fp_ = nullptr;
        }
        if (!committed_ && !tmp_path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(tmp_path_, ec);
        }
    }

    FileWriteGuard(const FileWriteGuard&) = delete;
    FileWriteGuard& operator=(const FileWriteGuard&) = delete;

    std::FILE* file() const noexcept { return fp_; }

    void close_file() {
        if (fp_ != nullptr) {
            const int rc = std::fclose(fp_);
            fp_ = nullptr;
            if (rc != 0) throw std::runtime_error("save_usage_profile: fclose failed");
        }
    }

    void mark_committed() noexcept { committed_ = true; }

  private:
    std::filesystem::path tmp_path_;
    std::FILE* fp_ = nullptr;
    bool committed_ = false;
};

}  // namespace

ExpertTierPolicy::ExpertTierPolicy(std::span<const int> experts_per_layer, uint64_t model_hash) {
    reset(experts_per_layer, model_hash);
}

void ExpertTierPolicy::reset(std::span<const int> experts_per_layer, uint64_t model_hash) {
    std::lock_guard lock(mu_);
    model_hash_ = model_hash;
    total_tokens_ = 0;
    swap_state_ = SwapState::idle;
    vmm_reclaim_active_ = false;
    layers_.clear();
    layers_.reserve(experts_per_layer.size());
    for (int count : experts_per_layer) {
        if (count <= 0 || static_cast<uint32_t>(count) > k_max_profile_experts) {
            throw std::invalid_argument("ExpertTierPolicy::reset: expert count out of range");
        }
        LayerEma le;
        le.ema_short.assign(static_cast<std::size_t>(count), 0.0f);
        le.ema_long.assign(static_cast<std::size_t>(count), 0.0f);
        layers_.push_back(std::move(le));
    }
}

void ExpertTierPolicy::record_hits(int layer, std::span<const int32_t> expert_ids,
                                   uint64_t tokens) {
    std::lock_guard lock(mu_);
    if (layer < 0 || static_cast<std::size_t>(layer) >= layers_.size()) return;
    LayerEma& le = layers_[static_cast<std::size_t>(layer)];
    const double ds = tokens == 1 ? k_ema_decay_short : std::pow(k_ema_decay_short, static_cast<double>(tokens));
    const double dl = tokens == 1 ? k_ema_decay_long : std::pow(k_ema_decay_long, static_cast<double>(tokens));
    const float fs = static_cast<float>(ds);
    const float fl = static_cast<float>(dl);
    const float inc_s = static_cast<float>(1.0 - k_ema_decay_short);
    const float inc_l = static_cast<float>(1.0 - k_ema_decay_long);
    for (float& v : le.ema_short) v *= fs;
    for (float& v : le.ema_long) v *= fl;
    for (int32_t id : expert_ids) {
        if (id >= 0 && static_cast<std::size_t>(id) < le.ema_short.size()) {
            le.ema_short[static_cast<std::size_t>(id)] += inc_s;
            le.ema_long[static_cast<std::size_t>(id)] += inc_l;
        }
    }
    if (layer == 0) total_tokens_ += tokens;
}

float ExpertTierPolicy::combined_score(int layer, int expert) const {
    std::lock_guard lock(mu_);
    if (layer < 0 || static_cast<std::size_t>(layer) >= layers_.size()) return 0.0f;
    const LayerEma& le = layers_[static_cast<std::size_t>(layer)];
    if (expert < 0 || static_cast<std::size_t>(expert) >= le.ema_short.size()) return 0.0f;
    const auto idx = static_cast<std::size_t>(expert);
    return 0.65f * le.ema_short[idx] + 0.35f * le.ema_long[idx];
}

uint64_t ExpertTierPolicy::total_tokens() const noexcept {
    std::lock_guard lock(mu_);
    return total_tokens_;
}

std::vector<ExpertSwapCandidate> ExpertTierPolicy::select_swaps(
    int layer, std::span<const uint8_t> is_resident, int max_swaps, int active_rows) const {
    std::lock_guard lock(mu_);
    if (max_swaps <= 0 || layer < 0 || static_cast<std::size_t>(layer) >= layers_.size()) {
        return {};
    }
    const LayerEma& le = layers_[static_cast<std::size_t>(layer)];
    if (is_resident.size() != le.ema_short.size()) return {};

    std::vector<std::pair<float, int>> cold_res;
    std::vector<std::pair<float, int>> hot_off;
    for (std::size_t e = 0; e < le.ema_short.size(); ++e) {
        const float score = 0.65f * le.ema_short[e] + 0.35f * le.ema_long[e];
        if (is_resident[e] != 0) {
            cold_res.emplace_back(score, static_cast<int>(e));
        } else {
            hot_off.emplace_back(score, static_cast<int>(e));
        }
    }
    std::sort(cold_res.begin(), cold_res.end(),
              [](const auto& a, const auto& b) {
                  return a.first != b.first ? a.first < b.first : a.second < b.second;
              });
    std::sort(hot_off.begin(), hot_off.end(),
              [](const auto& a, const auto& b) {
                  return a.first != b.first ? a.first > b.first : a.second < b.second;
              });

    const std::size_t limit = std::min({static_cast<std::size_t>(max_swaps), cold_res.size(), hot_off.size()});
    std::vector<ExpertSwapCandidate> out;
    out.reserve(limit);
    for (std::size_t i = 0; i < limit; ++i) {
        const float delta = hot_off[i].first - cold_res[i].first;
        if (delta <= 0.0f) break;
        out.push_back(ExpertSwapCandidate{
            .layer = layer,
            .promote_expert = hot_off[i].second,
            .demote_expert = cold_res[i].second,
            .active_rows = active_rows,
            .score_delta = delta,
        });
    }
    return out;
}

SwapState ExpertTierPolicy::swap_state() const noexcept {
    std::lock_guard lock(mu_);
    return swap_state_;
}

bool ExpertTierPolicy::try_begin_swap() {
    std::lock_guard lock(mu_);
    if (vmm_reclaim_active_ || swap_state_ != SwapState::idle) return false;
    swap_state_ = SwapState::usage_in_flight;
    return true;
}

bool ExpertTierPolicy::advance_swap(SwapState expected, SwapState next) {
    std::lock_guard lock(mu_);
    if (vmm_reclaim_active_ || swap_state_ != expected) return false;
    swap_state_ = next;
    return true;
}

void ExpertTierPolicy::unwind_swap() noexcept {
    std::lock_guard lock(mu_);
    swap_state_ = SwapState::idle;
}

bool ExpertTierPolicy::begin_vmm_reclaim() {
    std::lock_guard lock(mu_);
    if (vmm_reclaim_active_) return false;
    vmm_reclaim_active_ = true;
    swap_state_ = SwapState::idle;
    return true;
}

void ExpertTierPolicy::end_vmm_reclaim() noexcept {
    std::lock_guard lock(mu_);
    vmm_reclaim_active_ = false;
}

bool ExpertTierPolicy::is_vmm_reclaim_active() const noexcept {
    std::lock_guard lock(mu_);
    return vmm_reclaim_active_;
}

ExpertUsageProfile ExpertTierPolicy::snapshot_profile() const {
    std::lock_guard lock(mu_);
    ExpertUsageProfile prof{};
    prof.model_hash = model_hash_;
    prof.total_tokens = total_tokens_;
    prof.scores.resize(layers_.size());
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        const LayerEma& le = layers_[l];
        prof.scores[l].resize(le.ema_short.size());
        for (std::size_t e = 0; e < le.ema_short.size(); ++e) {
            prof.scores[l][e] = 0.65f * le.ema_short[e] + 0.35f * le.ema_long[e];
        }
    }
    return prof;
}

void ExpertTierPolicy::apply_profile(const ExpertUsageProfile& profile) {
    std::lock_guard lock(mu_);
    if (profile.model_hash != model_hash_ || profile.scores.size() != layers_.size()) {
        throw std::invalid_argument("ExpertTierPolicy::apply_profile: hash or layer mismatch");
    }
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        if (profile.scores[l].size() != layers_[l].ema_short.size()) {
            throw std::invalid_argument("ExpertTierPolicy::apply_profile: expert count mismatch");
        }
        for (float v : profile.scores[l]) {
            if (!std::isfinite(v) || v < 0.0f) {
                throw std::invalid_argument("ExpertTierPolicy::apply_profile: non-finite or negative score");
            }
        }
    }
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        layers_[l].ema_short = profile.scores[l];
        layers_[l].ema_long = profile.scores[l];
    }
    total_tokens_ = profile.total_tokens;
}

std::vector<ExpertSwapCandidate> bus_by_rows(std::span<const ExpertSwapCandidate> candidates) {
    std::vector<ExpertSwapCandidate> out(candidates.begin(), candidates.end());
    std::stable_sort(out.begin(), out.end(), [](const ExpertSwapCandidate& a, const ExpertSwapCandidate& b) {
        if (a.active_rows != b.active_rows) return a.active_rows > b.active_rows;
        if (a.score_delta != b.score_delta) return a.score_delta > b.score_delta;
        return a.layer < b.layer;
    });
    return out;
}

std::vector<int> compute_size_class_floor(std::span<const SizeClassFloorInput> layers,
                                          std::size_t budget_bytes) {
    std::vector<int> slots(layers.size(), 0);
    std::map<uint16_t, std::vector<std::size_t>> classes;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (layers[i].max_extra_slots > 0 && layers[i].slab_bytes > 0) {
            classes[layers[i].size_class_id].push_back(i);
        }
    }
    std::size_t rem = budget_bytes;
    for (const auto& [cls, members] : classes) {
        (void)cls;
        std::size_t cost = 0;
        bool overflow = false;
        for (std::size_t idx : members) {
            if (layers[idx].slab_bytes > std::numeric_limits<std::size_t>::max() - cost) {
                overflow = true;
                break;
            }
            cost += layers[idx].slab_bytes;
        }
        if (!overflow && cost <= rem) {
            for (std::size_t idx : members) slots[idx] = 1;
            rem -= cost;
        }
    }
    return slots;
}

bool save_usage_profile(const std::filesystem::path& path, const ExpertUsageProfile& profile) {
    if (profile.total_tokens < k_min_profile_tokens) return false;
    if (profile.scores.empty() || profile.scores.size() > k_max_profile_layers) {
        throw std::invalid_argument("save_usage_profile: invalid layer count");
    }

    std::vector<std::byte> payload;
    payload.reserve(32 + profile.scores.size() * 256);
    for (uint8_t b : k_profile_magic) payload.push_back(static_cast<std::byte>(b));
    append_u32_le(payload, k_profile_version);
    append_u64_le(payload, profile.model_hash);
    append_u32_le(payload, static_cast<uint32_t>(profile.scores.size()));
    append_u64_le(payload, profile.total_tokens);

    for (const std::vector<float>& row : profile.scores) {
        if (row.empty() || row.size() > k_max_profile_experts) {
            throw std::invalid_argument("save_usage_profile: invalid expert count");
        }
        append_u32_le(payload, static_cast<uint32_t>(row.size()));
        for (float v : row) {
            if (!std::isfinite(v) || v < 0.0f) {
                throw std::invalid_argument("save_usage_profile: non-finite or negative score");
            }
            append_f32_le(payload, v);
        }
    }
    const uint32_t crc = crc32_ieee(payload);
    append_u32_le(payload, crc);

    const std::filesystem::path tmp_path = os::unique_temp_path(path);
    std::FILE* fp = os::open_file_write(tmp_path);
    if (fp == nullptr) {
        throw std::runtime_error("save_usage_profile: failed to open temp file " +
                                 os::path_utf8(tmp_path));
    }
    FileWriteGuard guard(tmp_path, fp);
    if (std::fwrite(payload.data(), 1, payload.size(), guard.file()) != payload.size()) {
        throw std::runtime_error("save_usage_profile: fwrite failed");
    }
    if (std::fflush(guard.file()) != 0) {
        throw std::runtime_error("save_usage_profile: fflush failed");
    }
    os::sync_file(guard.file(), tmp_path);
    guard.close_file();
    os::atomic_replace(tmp_path, path);
    guard.mark_committed();
    return true;
}

ExpertUsageProfile load_usage_profile(const std::filesystem::path& path,
                                      uint64_t expected_model_hash,
                                      std::span<const int> expected_experts_per_layer) {
    const std::vector<std::byte> raw = os::read_file(path);
    constexpr std::size_t k_header_bytes = 8 + 4 + 8 + 4 + 8;
    constexpr std::size_t k_crc_bytes = 4;
    if (raw.size() < k_header_bytes + k_crc_bytes) {
        throw std::runtime_error("load_usage_profile: truncated profile");
    }
    for (std::size_t i = 0; i < k_profile_magic.size(); ++i) {
        if (std::to_integer<uint8_t>(raw[i]) != k_profile_magic[i]) {
            throw std::runtime_error("load_usage_profile: bad magic");
        }
    }
    const std::span<const std::byte> body(raw.data(), raw.size() - k_crc_bytes);
    std::size_t crc_off = raw.size() - k_crc_bytes;
    uint32_t stored_crc = 0;
    if (!read_u32_le(raw, crc_off, stored_crc) || stored_crc != crc32_ieee(body)) {
        throw std::runtime_error("load_usage_profile: CRC32 mismatch");
    }

    std::size_t off = k_profile_magic.size();
    uint32_t version = 0;
    uint64_t model_hash = 0;
    uint32_t num_layers = 0;
    uint64_t total_tokens = 0;
    if (!read_u32_le(body, off, version) || !read_u64_le(body, off, model_hash) ||
        !read_u32_le(body, off, num_layers) || !read_u64_le(body, off, total_tokens)) {
        throw std::runtime_error("load_usage_profile: corrupt header");
    }
    if (version != k_profile_version) {
        throw std::runtime_error("load_usage_profile: unsupported version");
    }
    if (model_hash != expected_model_hash) {
        throw std::runtime_error("load_usage_profile: model_hash mismatch");
    }
    if (num_layers == 0 || num_layers > k_max_profile_layers) {
        throw std::runtime_error("load_usage_profile: num_layers out of bounds");
    }
    if (!expected_experts_per_layer.empty() &&
        static_cast<std::size_t>(num_layers) != expected_experts_per_layer.size()) {
        throw std::runtime_error("load_usage_profile: layer count mismatch");
    }

    ExpertUsageProfile prof{};
    prof.model_hash = model_hash;
    prof.total_tokens = total_tokens;
    prof.scores.resize(num_layers);
    for (uint32_t l = 0; l < num_layers; ++l) {
        uint32_t num_experts = 0;
        if (!read_u32_le(body, off, num_experts)) {
            throw std::runtime_error("load_usage_profile: truncated layer header");
        }
        if (num_experts == 0 || num_experts > k_max_profile_experts) {
            throw std::runtime_error("load_usage_profile: expert count out of bounds");
        }
        if (!expected_experts_per_layer.empty() &&
            static_cast<int>(num_experts) != expected_experts_per_layer[l]) {
            throw std::runtime_error("load_usage_profile: expert count mismatch on layer " +
                                     std::to_string(l));
        }
        const std::size_t need_bytes = static_cast<std::size_t>(num_experts) * sizeof(float);
        if (body.size() - off < need_bytes) {
            throw std::runtime_error("load_usage_profile: truncated layer payload");
        }
        prof.scores[l].resize(num_experts);
        for (uint32_t e = 0; e < num_experts; ++e) {
            float val = 0.0f;
            if (!read_f32_le(body, off, val) || !std::isfinite(val) || val < 0.0f) {
                throw std::runtime_error("load_usage_profile: invalid score value");
            }
            prof.scores[l][e] = val;
        }
    }
    if (off != body.size()) {
        throw std::runtime_error("load_usage_profile: trailing bytes after payload");
    }
    return prof;
}

}  // namespace seppia::models
