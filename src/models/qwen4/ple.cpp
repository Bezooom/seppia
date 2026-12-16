#include "core/os.h"
#include "models/qwen4/ple.h"

#include "core/check.h"
#include "core/gguf.h"
#include "core/math.h"
#include "models/common/weight_helpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

constexpr uint64_t k_splitmix_gamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t k_prime_stride = 10007ULL;

bool is_prime_u64(uint64_t v) noexcept {
    if (v < 2) return false;
    if ((v & 1ULL) == 0) return v == 2;
    const uint64_t lim = static_cast<uint64_t>(std::sqrt(static_cast<double>(v)));
    for (uint64_t d = 3; d <= lim; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

uint64_t next_prime_after(uint64_t v) noexcept {
    uint64_t p = v + 1;
    while (!is_prime_u64(p)) ++p;
    return p;
}

std::vector<uint64_t> read_u64_tensor(const checkpoint::Bundle& bundle, std::string_view name) {
    const checkpoint::TensorInfo& t = bundle.require(name);
    const std::vector<std::byte> raw = bundle.read_bytes(name);
    std::vector<uint64_t> out;
    if (t.storage == weights::Storage::i64) {
        const std::size_t n = raw.size() / sizeof(int64_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int64_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int64_t), sizeof(int64_t));
            out[i] = static_cast<uint64_t>(v);
        }
    } else if (t.storage == weights::Storage::i32) {
        const std::size_t n = raw.size() / sizeof(int32_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int32_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int32_t), sizeof(int32_t));
            out[i] = static_cast<uint64_t>(v);
        }
    } else {
        throw std::runtime_error("ple: unsupported integer tensor storage for " + std::string(name));
    }
    return out;
}

}  // namespace

PleParams PleParams::from_config(const ModelConfig& cfg, uint64_t seed, int ple_index) {
    PleParams p{};
    p.layer_idx = cfg.ple_layer_idx;
    p.ngram_size = cfg.ple_ngram_size > 0 ? cfg.ple_ngram_size : k_ple_ngram_size;
    p.heads_per_ngram =
        cfg.ple_heads_per_ngram > 0 ? cfg.ple_heads_per_ngram : k_ple_heads_per_ngram;
    p.n_heads = (p.ngram_size - 1) * p.heads_per_ngram;
    p.embed_dim = cfg.ple_embed_dim > 0 ? cfg.ple_embed_dim : k_ple_embed_dim;
    p.head_dim = p.n_heads > 0 ? (p.embed_dim / p.n_heads) : k_ple_head_dim;
    p.conv_k = cfg.ple_conv_k > 0 ? cfg.ple_conv_k : k_ple_conv_k;
    p.eos_token_id = cfg.ple_eos_token_id > 0 ? cfg.ple_eos_token_id : 248044;
    p.image_token_id = cfg.ple_image_token_id > 0 ? cfg.ple_image_token_id : p.eos_token_id;

    SEPPIA_CHECK(p.ngram_size >= 2 && p.ngram_size <= k_max_ple_ngram, "ple: invalid ngram_size");
    SEPPIA_CHECK(p.n_heads > 0 && p.n_heads <= k_max_ple_heads, "ple: invalid n_heads");

    const uint64_t vocab =
        cfg.vocab_size > 0 ? static_cast<uint64_t>(cfg.vocab_size) : uint64_t{248320};
    const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t half_bound = std::max<uint64_t>(1, (max_i64 / vocab) / 2);
    const uint64_t base_seed = seed + k_prime_stride * static_cast<uint64_t>(ple_index);
    for (int i = 0; i < p.ngram_size; ++i) {
        const uint64_t v = base_seed + k_splitmix_gamma * static_cast<uint64_t>(i + 1);
        p.multipliers[static_cast<std::size_t>(i)] = 2 * (math::splitmix64(v) % half_bound) + 1;
    }

    const uint64_t base_vocab =
        cfg.ple_vocab_base > 0 ? static_cast<uint64_t>(cfg.ple_vocab_base) : uint64_t{10000000};
    uint64_t prime = base_vocab - 1;
    for (int skip = 0; skip < ple_index * p.n_heads; ++skip) prime = next_prime_after(prime);

    uint64_t offset = 0;
    for (int h = 0; h < p.n_heads; ++h) {
        prime = next_prime_after(prime);
        p.head_vocab_sizes[static_cast<std::size_t>(h)] = static_cast<uint32_t>(prime);
        p.head_offsets[static_cast<std::size_t>(h)] = static_cast<uint32_t>(offset);
        offset += prime;
    }
    const uint64_t div =
        cfg.ple_vocab_divisor > 0 ? static_cast<uint64_t>(cfg.ple_vocab_divisor) : uint64_t{512};
    p.total_rows = ((offset + div - 1) / div) * div;
    return p;
}

PleParams PleParams::from_bundle(const ModelConfig& cfg, const checkpoint::Bundle& bundle) {
    PleParams p = from_config(cfg);
    auto read_gguf_ple = [&](const gguf::File* gf) -> bool {
        if (gf == nullptr) return false;
        const gguf::File& f = *gf;
        const std::string arch(f.kv_string("general.architecture").value_or("qwen4exp"));
        const std::string pfx = arch + ".";
        const auto mults = model::gguf_u64_array(f, pfx + "ple.layer_multipliers");
        const auto offs = model::gguf_u64_array(f, pfx + "ple.head_offsets");
        const auto vocs = model::gguf_u64_array(f, pfx + "ple.head_vocab_sizes");
        if (mults.empty() && offs.empty() && vocs.empty()) return false;
        if (mults.size() >= static_cast<std::size_t>(p.ngram_size)) {
            for (int i = 0; i < p.ngram_size; ++i) {
                p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
            }
        }
        if (offs.size() >= static_cast<std::size_t>(p.n_heads) &&
            vocs.size() >= static_cast<std::size_t>(p.n_heads)) {
            uint64_t max_end = 0;
            for (int h = 0; h < p.n_heads; ++h) {
                p.head_offsets[static_cast<std::size_t>(h)] =
                    static_cast<uint32_t>(offs[static_cast<std::size_t>(h)]);
                p.head_vocab_sizes[static_cast<std::size_t>(h)] =
                    static_cast<uint32_t>(vocs[static_cast<std::size_t>(h)]);
                max_end = std::max(max_end,
                                   offs[static_cast<std::size_t>(h)] + vocs[static_cast<std::size_t>(h)]);
            }
            p.total_rows = std::max(p.total_rows, max_end);
        }
        return true;
    };
    const gguf::File* const gf_ple = bundle.gguf_of("per_layer_token_embd.weight");
    const gguf::File* const gf_main = bundle.gguf();
    if (read_gguf_ple(gf_ple)) return p;
    if (gf_main != gf_ple && read_gguf_ple(gf_main)) return p;
    if (gf_ple != nullptr || gf_main != nullptr) return p;

    const int lyr = p.layer_idx >= 0 ? p.layer_idx : k_ple_layer;
    const std::string bases[2] = {
        "model.language_model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
    };
    for (const std::string& base : bases) {
        if (!bundle.contains(base + "layer_multipliers")) continue;
        const auto mults = read_u64_tensor(bundle, base + "layer_multipliers");
        const auto offs = read_u64_tensor(bundle, base + "ngram_heads_offsets");
        const auto vocs = read_u64_tensor(bundle, base + "ngram_heads_vocab_sizes");
        for (int i = 0; i < p.ngram_size && i < static_cast<int>(mults.size()); ++i) {
            p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
        }
        uint64_t max_end = 0;
        for (int h = 0; h < p.n_heads && h < static_cast<int>(offs.size()) &&
                        h < static_cast<int>(vocs.size());
             ++h) {
            p.head_offsets[static_cast<std::size_t>(h)] =
                static_cast<uint32_t>(offs[static_cast<std::size_t>(h)]);
            p.head_vocab_sizes[static_cast<std::size_t>(h)] =
                static_cast<uint32_t>(vocs[static_cast<std::size_t>(h)]);
            max_end = std::max(max_end,
                               offs[static_cast<std::size_t>(h)] + vocs[static_cast<std::size_t>(h)]);
        }
        if (max_end > 0) p.total_rows = std::max(p.total_rows, max_end);
        break;
    }
    return p;
}

void hash_tokens(const PleParams& params, std::span<const int32_t> tokens,
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows) noexcept {
    const int n_tokens = static_cast<int>(tokens.size());
    const int n_gram = params.ngram_size;
    const int n_heads = params.n_heads;
    const int per_gram = params.heads_per_ngram;
    const int32_t eos = params.eos_token_id;
    const int32_t fallback_tok = params.image_token_id != 0 ? params.image_token_id : eos;
    const int n_prev = static_cast<int>(prev_tokens.size());

    for (int i = 0; i < n_tokens; ++i) {
        std::array<int64_t, k_max_ple_ngram> ctx{};
        const int32_t cur = tokens[static_cast<std::size_t>(i)];
        ctx[0] = cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(fallback_tok);

        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut) {
                if (i >= s) {
                    t = tokens[static_cast<std::size_t>(i - s)];
                } else {
                    const int prev_idx = n_prev - (s - i);
                    if (prev_idx >= 0 && prev_idx < n_prev) {
                        t = prev_tokens[static_cast<std::size_t>(prev_idx)];
                    }
                }
            }
            if (cut || t < 0 || t == eos) {
                cut = true;
                ctx[static_cast<std::size_t>(s)] = eos;
            } else {
                ctx[static_cast<std::size_t>(s)] = t;
            }
        }

        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * params.multipliers[0];
        for (int n = 2; n <= n_gram; ++n) {
            mixed ^= static_cast<uint64_t>(ctx[static_cast<std::size_t>(n - 1)]) *
                     params.multipliers[static_cast<std::size_t>(n - 1)];
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base + g;
                const uint64_t row =
                    (mixed % params.head_vocab_sizes[static_cast<std::size_t>(h)]) +
                    params.head_offsets[static_cast<std::size_t>(h)];
                out_rows[static_cast<std::size_t>(i * n_heads + h)] = static_cast<int32_t>(row);
            }
        }
    }
}

std::size_t storage_row_bytes(weights::Storage storage, int cols) {
    SEPPIA_CHECK(cols > 0, "ple: invalid row cols");
    switch (storage) {
        case weights::Storage::f32:
        case weights::Storage::f16:
        case weights::Storage::bf16:
        case weights::Storage::fp8_e4m3:
        case weights::Storage::u8:
        case weights::Storage::i8:
        case weights::Storage::q4_0:
        case weights::Storage::q4_1:
        case weights::Storage::q5_0:
        case weights::Storage::q8_0:
        case weights::Storage::iq4_nl:
        case weights::Storage::mxfp4:
        case weights::Storage::q2_k:
        case weights::Storage::q3_k:
        case weights::Storage::q4_k:
        case weights::Storage::q5_k:
        case weights::Storage::q6_k:
        case weights::Storage::iq4_xs: {
            const auto rb = weights::storage_bytes(storage, static_cast<std::size_t>(cols));
            SEPPIA_CHECK(rb.has_value(), "ple: row cols incompatible with PLE table storage");
            return *rb;
        }
        default:
            throw std::runtime_error("ple: unsupported PLE table storage");
    }
}

PleIoMode select_ple_host_io_mode(std::size_t table_bytes) noexcept {
    return select_host_table_io_mode(table_bytes);
}

std::size_t select_ple_cache_bytes(std::size_t table_bytes, std::optional<std::size_t> requested) {
    return select_host_table_cache_bytes(table_bytes, requested, "ple_cache_clamped", "qwen4");
}

void PleHostTable::start_prefault() {
    table_.start_prefault(env::flag("SEPPIA_PLE_PREFAULT"));
}

bool PleHostTable::load_from_bundle(const PleParams& params, const checkpoint::Bundle& bundle,
                                    bool auto_prefault) {
    table_.reset();
    params_ = params;
    fp8_scale_ = 1.0f;

    if (const checkpoint::TensorInfo* gg = bundle.find("per_layer_token_embd.weight");
        gg != nullptr) {
        storage_ = gg->storage;
        const std::size_t rb = storage_row_bytes(storage_, params.head_dim);
        SEPPIA_CHECK(rb > 0 && (gg->bytes % rb) == 0, "ple: GGUF table byte size mismatch");
        table_.set_row_bytes(rb);
        table_.append_mapped_shard(gg->file_path, gg->file_offset, gg->bytes / rb);
        if (bundle.contains("per_layer_token_embd.scale")) {
            const std::vector<float> sc = bundle.read_f32("per_layer_token_embd.scale");
            if (!sc.empty()) fp8_scale_ = sc[0];
        }
        if (auto_prefault) start_prefault();
        return true;
    }

    const int lyr = params.layer_idx >= 0 ? params.layer_idx : k_ple_layer;
    const std::string prefixes[2] = {
        "model.language_model.layers." + std::to_string(lyr) +
            ".ple.ple_embedding.ngram_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.ngram_embedding.",
    };

    for (const std::string& pfx : prefixes) {
        if (const checkpoint::TensorInfo* single = bundle.find(pfx + "weight"); single != nullptr) {
            storage_ = single->storage;
            const std::size_t rb = storage_row_bytes(storage_, params.head_dim);
            SEPPIA_CHECK(rb > 0 && (single->bytes % rb) == 0,
                         "ple: safetensors table byte size mismatch");
            table_.set_row_bytes(rb);
            table_.append_mapped_shard(single->file_path, single->file_offset, single->bytes / rb);
        } else if (bundle.contains(pfx + "shard_0.weight")) {
            std::size_t rb = 0;
            for (int s = 0;; ++s) {
                const checkpoint::TensorInfo* ti =
                    bundle.find(pfx + "shard_" + std::to_string(s) + ".weight");
                if (ti == nullptr) break;
                if (s == 0) {
                    storage_ = ti->storage;
                    rb = storage_row_bytes(storage_, params.head_dim);
                    table_.set_row_bytes(rb);
                } else {
                    SEPPIA_CHECK(ti->storage == storage_, "ple: mixed shard storage");
                }
                SEPPIA_CHECK(rb > 0 && (ti->bytes % rb) == 0, "ple: shard byte size mismatch");
                table_.append_mapped_shard(ti->file_path, ti->file_offset, ti->bytes / rb);
            }
        } else {
            continue;
        }

        if (bundle.contains(pfx + "weight_scale")) {
            const std::vector<float> sc = bundle.read_f32(pfx + "weight_scale");
            SEPPIA_CHECK(!sc.empty() && std::isfinite(sc[0]) && sc[0] > 0.0f,
                         "ple: invalid safetensors weight_scale");
            fp8_scale_ = sc[0];
        } else if (storage_ == weights::Storage::fp8_e4m3) {
            SEPPIA_CHECK(false, "ple: FP8 safetensors PLE table missing weight_scale");
        }
        if (table_.loaded() && auto_prefault) start_prefault();
        return table_.loaded();
    }

    return false;
}

}  // namespace seppia::models::qwen4
