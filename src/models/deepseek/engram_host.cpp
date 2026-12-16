#include "models/deepseek/engram_host.h"

#include "core/check.h"
#include "models/common/weight_helpers.h"
#include "text/unicode.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace seppia::models::deepseek {
namespace {

bool is_prime_u64(uint64_t n) noexcept {
    if (n < 2u) return false;
    if ((n & 1u) == 0u) return n == 2u;
    if (n % 3u == 0u) return n == 3u;
    for (uint64_t i = 5u; i <= n / i; i += 6u) {
        if (n % i == 0u || n % (i + 2u) == 0u) return false;
    }
    return true;
}

struct U128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
};

U128 u128_add(U128 a, U128 b) noexcept {
    const uint64_t lo = a.lo + b.lo;
    const uint64_t carry = (lo < a.lo) ? 1ull : 0ull;
    return U128{lo, a.hi + b.hi + carry};
}

U128 u128_mul64(uint64_t a, uint64_t b) noexcept {
    const uint64_t a0 = a & 0xFFFFFFFFull;
    const uint64_t a1 = a >> 32;
    const uint64_t b0 = b & 0xFFFFFFFFull;
    const uint64_t b1 = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFull) + (p10 & 0xFFFFFFFFull);
    const uint64_t lo = (p00 & 0xFFFFFFFFull) | (mid << 32);
    const uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return U128{lo, hi};
}

U128 u128_mul(U128 a, U128 b) noexcept {
    U128 r = u128_mul64(a.lo, b.lo);
    r.hi += a.lo * b.hi + a.hi * b.lo;
    return r;
}

struct Pcg64 {
    U128 state{};
    U128 inc{};

    static constexpr U128 k_mult{0x4385DF649FCCF645ull, 0x2360ED051FC65DA4ull};

    explicit Pcg64(uint64_t seed) noexcept {
        uint32_t pool[4] = {0u, 0u, 0u, 0u};
        uint32_t ent[2] = {static_cast<uint32_t>(seed & 0xFFFFFFFFu),
                           static_cast<uint32_t>(seed >> 32)};
        const int ent_len = (ent[1] != 0u) ? 2 : 1;

        uint32_t hash_const = 0x43b0d7e5u;
        auto hashmix = [&](uint32_t v) -> uint32_t {
            v ^= hash_const;
            hash_const *= 0x931e8875u;
            v *= hash_const;
            v ^= v >> 16;
            return v;
        };
        auto mix = [](uint32_t x, uint32_t y) -> uint32_t {
            uint32_t r = 0xca01f9ddu * x - 0x4973f715u * y;
            r ^= r >> 16;
            return r;
        };

        for (int i = 0; i < 4; ++i) {
            pool[i] = hashmix(i < ent_len ? ent[i] : 0u);
        }
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                if (i != j) pool[j] = mix(pool[j], hashmix(pool[i]));
            }
        }

        uint32_t out[8];
        uint32_t hc = 0x43b0d7e5u;
        for (int i = 0; i < 8; ++i) {
            uint32_t v = pool[i & 3] ^ hc;
            hc *= 0x931e8875u;
            v *= hc;
            v ^= v >> 16;
            out[i] = v;
        }
        const U128 init_state{
            static_cast<uint64_t>(out[0]) | (static_cast<uint64_t>(out[1]) << 32),
            static_cast<uint64_t>(out[2]) | (static_cast<uint64_t>(out[3]) << 32),
        };
        const U128 init_inc{
            static_cast<uint64_t>(out[4]) | (static_cast<uint64_t>(out[5]) << 32),
            static_cast<uint64_t>(out[6]) | (static_cast<uint64_t>(out[7]) << 32),
        };
        state = U128{0ull, 0ull};
        inc = U128{(init_inc.lo << 1) | 1ull, (init_inc.hi << 1) | (init_inc.lo >> 63)};
        step();
        state = u128_add(state, init_state);
        step();
    }

    void step() noexcept { state = u128_add(u128_mul(state, k_mult), inc); }

    uint64_t next_u64() noexcept {
        step();
        const uint64_t x = state.hi ^ state.lo;
        const unsigned rot = static_cast<unsigned>(state.hi >> 58);
        return (x >> rot) | (x << ((64u - rot) & 63u));
    }

    uint64_t bounded(uint64_t upper_exclusive) noexcept {
        if (upper_exclusive <= 1u) return 0u;
        const uint64_t rng = upper_exclusive - 1u;
        uint64_t mask = rng;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;
        for (;;) {
            const uint64_t v = next_u64() & mask;
            if (v <= rng) return v;
        }
    }
};

}  // namespace

std::vector<uint64_t> compute_engram_primes(int vocab_base, int count) {
    SEPPIA_CHECK(vocab_base > 0 && count > 0, "deepseek::compute_engram_primes: invalid args");
    std::vector<uint64_t> primes;
    primes.reserve(static_cast<std::size_t>(count));
    uint64_t cand = static_cast<uint64_t>(vocab_base) + 1u;
    if ((cand & 1u) == 0u) ++cand;
    while (static_cast<int>(primes.size()) < count) {
        if (is_prime_u64(cand)) primes.push_back(cand);
        cand += 2u;
    }
    return primes;
}

std::array<uint64_t, k_engram_max_ngram> compute_engram_multipliers(int layer_id,
                                                                    int compressed_vocab_size) {
    SEPPIA_CHECK(compressed_vocab_size > 0,
                 "deepseek::compute_engram_multipliers: compressed_vocab_size must be > 0");
    const uint64_t max_val =
        (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) /
         static_cast<uint64_t>(compressed_vocab_size)) /
        2ull;
    const uint64_t seed = 10007ull * static_cast<uint64_t>(std::max(0, layer_id));
    Pcg64 rng(seed);
    std::array<uint64_t, k_engram_max_ngram> out{};
    for (int i = 0; i < k_engram_max_ngram; ++i) {
        out[static_cast<std::size_t>(i)] = rng.bounded(max_val) * 2ull + 1ull;
    }
    return out;
}

EngramParams EngramParams::build(const EngramHashConfig& cfg,
                                 std::span<const std::string> vocab_pieces) {
    SEPPIA_CHECK(cfg.vocab_size > 0, "deepseek::EngramParams::build: vocab_size must be > 0");
    SEPPIA_CHECK(cfg.max_ngram_size >= 2 && cfg.max_ngram_size <= k_engram_max_ngram,
                 "deepseek::EngramParams::build: invalid max_ngram_size");
    const int n_orders = cfg.max_ngram_size - 1;
    const int total_h = n_orders * cfg.heads_per_ngram;
    SEPPIA_CHECK(total_h > 0 && total_h <= k_engram_total_heads,
                 "deepseek::EngramParams::build: invalid head count");

    EngramParams p{};
    p.cfg = cfg;
    p.total_heads = total_h;
    p.compressed_vocab.resize(static_cast<std::size_t>(cfg.vocab_size));

    if (!vocab_pieces.empty()) {
        std::unordered_map<std::string, int32_t> key_to_id;
        key_to_id.reserve(vocab_pieces.size());
        int32_t next_id = 0;
        const int n = std::min(cfg.vocab_size, static_cast<int>(vocab_pieces.size()));
        for (int i = 0; i < n; ++i) {
            std::string key = text::unicode::normalize_ngram_key(vocab_pieces[static_cast<std::size_t>(i)]);
            auto [it, inserted] = key_to_id.emplace(std::move(key), next_id);
            if (inserted) ++next_id;
            p.compressed_vocab[static_cast<std::size_t>(i)] = it->second;
        }
        for (int i = n; i < cfg.vocab_size; ++i) {
            p.compressed_vocab[static_cast<std::size_t>(i)] = next_id++;
        }
        p.compressed_vocab_size = next_id;
    } else {
        for (int i = 0; i < cfg.vocab_size; ++i) {
            p.compressed_vocab[static_cast<std::size_t>(i)] = i;
        }
        p.compressed_vocab_size = cfg.vocab_size;
    }

    const int pad_idx =
        (cfg.pad_token_id >= 0 && cfg.pad_token_id < cfg.vocab_size) ? cfg.pad_token_id : 0;
    p.compressed_pad_id = p.compressed_vocab[static_cast<std::size_t>(pad_idx)];
    p.multipliers = compute_engram_multipliers(cfg.layer_id, p.compressed_vocab_size);

    const int skip_primes = std::max(0, cfg.layer_ordinal) * total_h;
    const std::vector<uint64_t> all_primes =
        compute_engram_primes(cfg.vocab_base, skip_primes + total_h);
    uint64_t off = 0;
    for (int h = 0; h < total_h; ++h) {
        const uint64_t pr = all_primes[static_cast<std::size_t>(skip_primes + h)];
        p.head_primes[static_cast<std::size_t>(h)] = pr;
        p.head_offsets[static_cast<std::size_t>(h)] = off;
        off += pr;
    }
    p.total_rows = off;
    return p;
}

EngramParams EngramParams::from_bundle(const EngramHashConfig& cfg,
                                       const checkpoint::Bundle& bundle,
                                       std::span<const std::string> vocab_pieces) {
    const gguf::File* gf = bundle.gguf();
    if (gf == nullptr) {
        return build(cfg, vocab_pieces);
    }

    std::span<const std::string> pieces = vocab_pieces;
    if (pieces.empty()) {
        if (const auto* toks = gf->kv_string_array("tokenizer.ggml.tokens");
            toks != nullptr && !toks->empty()) {
            pieces = std::span<const std::string>(toks->data(), toks->size());
        }
    }

    const std::string arch(gf->kv_string("general.architecture").value_or("deepseek41"));
    const std::string pfx = arch + ".";
    EngramHashConfig eff = cfg;
    if (const auto v = gf->kv_i64(pfx + "engram.pad_token_id"); v.has_value()) {
        eff.pad_token_id = static_cast<int32_t>(*v);
    }
    if (const auto v = gf->kv_u64(pfx + "engram.vocab_size"); v.has_value() && *v > 0) {
        eff.vocab_base = static_cast<int>(*v);
    }
    if (const auto v = gf->kv_u64(pfx + "ple.ngram_size"); v.has_value() && *v >= 2) {
        eff.max_ngram_size = static_cast<int>(*v);
    }
    if (const auto v = gf->kv_u64(pfx + "ple.heads_per_ngram"); v.has_value() && *v > 0) {
        eff.heads_per_ngram = static_cast<int>(*v);
    }
    if (const auto v = gf->kv_u64(pfx + "embedding_length_per_layer_input");
        v.has_value() && *v > 0) {
        eff.head_dim = static_cast<int>(*v);
    }

    EngramParams p = build(eff, pieces);
    const int ord = std::max(0, eff.layer_ordinal);

    if (const auto* tok_map = gf->kv_i32_array(pfx + "engram.token_map");
        tok_map != nullptr && !tok_map->empty()) {
        const std::size_t n = std::min(p.compressed_vocab.size(), tok_map->size());
        int32_t max_id = 0;
        for (std::size_t i = 0; i < n; ++i) {
            p.compressed_vocab[i] = (*tok_map)[i];
            if ((*tok_map)[i] > max_id) max_id = (*tok_map)[i];
        }
        p.compressed_vocab_size = max_id + 1;
        if (const auto cv = gf->kv_u64(pfx + "engram.compressed_vocab_size");
            cv.has_value() && *cv > 0) {
            p.compressed_vocab_size = static_cast<int32_t>(*cv);
        }
        const int pad_idx =
            (eff.pad_token_id >= 0 && eff.pad_token_id < static_cast<int>(p.compressed_vocab.size()))
                ? eff.pad_token_id
                : 0;
        p.compressed_pad_id = p.compressed_vocab[static_cast<std::size_t>(pad_idx)];
        p.multipliers = compute_engram_multipliers(eff.layer_id, p.compressed_vocab_size);
    }

    const auto mults = model::gguf_u64_array(*gf, pfx + "ple.layer_multipliers");
    const std::size_t m_base = static_cast<std::size_t>(ord) * static_cast<std::size_t>(eff.max_ngram_size);
    if (mults.size() >= m_base + static_cast<std::size_t>(eff.max_ngram_size)) {
        for (int i = 0; i < eff.max_ngram_size; ++i) {
            p.multipliers[static_cast<std::size_t>(i)] = mults[m_base + static_cast<std::size_t>(i)];
        }
    }

    const auto offs = model::gguf_u64_array(*gf, pfx + "ple.head_offsets");
    const auto vocs = model::gguf_u64_array(*gf, pfx + "ple.head_vocab_sizes");
    const std::size_t h_base = static_cast<std::size_t>(ord) * static_cast<std::size_t>(p.total_heads);
    if (offs.size() >= h_base + static_cast<std::size_t>(p.total_heads) &&
        vocs.size() >= h_base + static_cast<std::size_t>(p.total_heads)) {
        uint64_t max_end = 0;
        for (int h = 0; h < p.total_heads; ++h) {
            const uint64_t o = offs[h_base + static_cast<std::size_t>(h)];
            const uint64_t pr = vocs[h_base + static_cast<std::size_t>(h)];
            p.head_offsets[static_cast<std::size_t>(h)] = o;
            p.head_primes[static_cast<std::size_t>(h)] = pr;
            max_end = std::max(max_end, o + pr);
        }
        p.total_rows = max_end;
    }
    return p;
}

void hash_engram_tokens(const EngramParams& params, std::span<const int32_t> tokens,
                        std::span<const int32_t> prev_tokens,
                        std::span<uint64_t> out_rows) noexcept {
    const int n_tok = static_cast<int>(tokens.size());
    const int total_h = params.total_heads;
    if (n_tok <= 0 || total_h <= 0 || params.total_rows == 0) return;
    const int max_n = params.cfg.max_ngram_size;
    const int h_per_n = params.cfg.heads_per_ngram;
    const int vocab_sz = static_cast<int>(params.compressed_vocab.size());
    const int32_t pad_id = params.compressed_pad_id;
    const int32_t img_id = params.cfg.image_token_id;
    const int n_prev = static_cast<int>(prev_tokens.size());

    auto is_dead = [&](int32_t raw_id) noexcept -> bool {
        return raw_id < 0 || raw_id == img_id || raw_id >= vocab_sz;
    };
    auto map_tok = [&](int32_t raw_id) noexcept -> uint64_t {
        if (is_dead(raw_id)) return static_cast<uint64_t>(pad_id);
        return static_cast<uint64_t>(params.compressed_vocab[static_cast<std::size_t>(raw_id)]);
    };
    auto raw_at = [&](int idx) noexcept -> int32_t {
        if (idx >= 0) return tokens[static_cast<std::size_t>(idx)];
        const int p_idx = n_prev + idx;
        if (p_idx >= 0 && p_idx < n_prev) return prev_tokens[static_cast<std::size_t>(p_idx)];
        return params.cfg.pad_token_id;
    };

    for (int pos = 0; pos < n_tok; ++pos) {
        std::array<uint64_t, k_engram_max_ngram> win{};
        bool hit_boundary = false;
        for (int k = 0; k < max_n; ++k) {
            const int32_t raw = raw_at(pos - k);
            if (is_dead(raw)) {
                hit_boundary = true;
            }
            win[static_cast<std::size_t>(k)] =
                hit_boundary ? static_cast<uint64_t>(pad_id) : map_tok(raw);
        }

        uint64_t rolling = win[0] * params.multipliers[0];
        uint64_t* dst = out_rows.data() + static_cast<std::size_t>(pos) * static_cast<std::size_t>(total_h);
        int h_idx = 0;
        for (int n = 2; n <= max_n; ++n) {
            rolling ^= (win[static_cast<std::size_t>(n - 1)] *
                        params.multipliers[static_cast<std::size_t>(n - 1)]);
            for (int j = 0; j < h_per_n; ++j, ++h_idx) {
                const uint64_t pr = params.head_primes[static_cast<std::size_t>(h_idx)];
                const uint64_t off = params.head_offsets[static_cast<std::size_t>(h_idx)];
                dst[static_cast<std::size_t>(h_idx)] = (rolling % pr) + off;
            }
        }
    }
}

std::size_t engram_storage_row_bytes(weights::Storage storage, int head_dim) {
    SEPPIA_CHECK(head_dim > 0 && (head_dim % 32) == 0,
                 "deepseek::engram_storage_row_bytes: invalid head_dim");
    const auto d = static_cast<std::size_t>(head_dim);
    switch (storage) {
        case weights::Storage::bf16:
        case weights::Storage::f16:
            return d * 2u;
        case weights::Storage::fp8_e8m0:
        case weights::Storage::i8:
        case weights::Storage::u8:
            return d + d / 32u;
        case weights::Storage::mxfp4:
            return (d / 32u) * 17u;
        case weights::Storage::iq4_nl:
            return (d / 32u) * 18u;
        case weights::Storage::q5_k:
            return (d / 256u) * 176u;
        case weights::Storage::q6_k:
            return (d / 256u) * 210u;
        default:
            throw std::invalid_argument("deepseek::engram_storage_row_bytes: unsupported storage");
    }
}

bool EngramHostTable::load_from_shards(const EngramParams& params, const checkpoint::Bundle& bundle,
                                       std::span<const std::string> shard_names,
                                       bool auto_prefault) {
    if (shard_names.empty()) return false;
    table_.reset();
    params_ = params;

    uint64_t accum_rows = 0;
    bool first = true;
    for (const std::string& name : shard_names) {
        const checkpoint::TensorInfo* ti = bundle.find(name);
        if (ti == nullptr) {
            throw std::runtime_error("deepseek::EngramHostTable: missing shard tensor " + name);
        }
        if (ti->shape.size() < 2) {
            throw std::runtime_error("deepseek::EngramHostTable: invalid shard rank for " + name);
        }
        if (first) {
            storage_ = ti->storage;
            const std::size_t rb = engram_storage_row_bytes(storage_, params_.cfg.head_dim);
            table_.set_row_bytes(rb);
            first = false;
        }
        const uint64_t rows = (ti->source_container == weights::Container::gguf)
                                  ? static_cast<uint64_t>(ti->shape[1])
                                  : static_cast<uint64_t>(ti->shape[0]);
        if (ti->bytes < rows * table_.row_bytes()) {
            throw std::runtime_error("deepseek::EngramHostTable: truncated shard " + name);
        }
        table_.append_mapped_shard(ti->file_path, ti->file_offset, rows);
        accum_rows += rows;
    }

    if (params_.total_rows > 0 && accum_rows < params_.total_rows) {
        throw std::runtime_error("deepseek::EngramHostTable: shard rows fewer than params.total_rows");
    }
    if (auto_prefault) table_.start_prefault();
    return true;
}

void EngramHostTable::bind_memory_view(const EngramParams& params, const std::byte* data,
                                       uint64_t row_count, weights::Storage storage) {
    params_ = params;
    storage_ = storage;
    table_.set_memory_view(data, row_count, engram_storage_row_bytes(storage, params.cfg.head_dim));
}

}  // namespace seppia::models::deepseek
