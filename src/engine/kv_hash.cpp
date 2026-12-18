#include "engine/kv_pool.h"

#include "core/math.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace seppia {
namespace {

constexpr std::array<uint32_t, 64> k_sha256_round = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
    0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
    0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
    0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
    0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
    0xc67178f2u,
};

constexpr uint32_t rotr32(uint32_t v, unsigned bits) noexcept {
    return (v >> bits) | (v << (32u - bits));
}

class Sha256 {
  public:
    void update(const uint8_t* data, std::size_t len_bytes) noexcept {
        total_bytes_ += static_cast<uint64_t>(len_bytes);
        std::size_t off = 0;
        if (buf_len_ > 0) {
            const std::size_t take = std::min(len_bytes, std::size_t{64} - buf_len_);
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
        while (off + 64 <= len_bytes) {
            compress(data + off);
            off += 64;
        }
        if (off < len_bytes) {
            buf_len_ = len_bytes - off;
            std::memcpy(buf_.data(), data + off, buf_len_);
        }
    }

    void update_u32_le(uint32_t v) noexcept {
        const std::array<uint8_t, 4> bytes = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8) & 0xFFu),
            static_cast<uint8_t>((v >> 16) & 0xFFu),
            static_cast<uint8_t>((v >> 24) & 0xFFu),
        };
        update(bytes.data(), bytes.size());
    }

    void update_u64_le(uint64_t v) noexcept {
        update_u32_le(static_cast<uint32_t>(v & 0xFFFFFFFFULL));
        update_u32_le(static_cast<uint32_t>(v >> 32));
    }

    std::array<uint64_t, 4> finish() noexcept {
        const uint64_t bit_len = total_bytes_ * 8u;
        const uint8_t pad_one = 0x80u;
        update(&pad_one, 1);
        std::array<uint8_t, 64> zeros{};
        if (buf_len_ > 56) update(zeros.data(), 64 - buf_len_);
        if (buf_len_ < 56) update(zeros.data(), 56 - buf_len_);
        std::array<uint8_t, 8> len_be{};
        for (int i = 0; i < 8; ++i) {
            len_be[static_cast<std::size_t>(i)] =
                static_cast<uint8_t>((bit_len >> ((7 - i) * 8)) & 0xFFu);
        }
        update(len_be.data(), len_be.size());

        std::array<uint64_t, 4> out{};
        for (std::size_t i = 0; i < 4; ++i) {
            out[i] = (static_cast<uint64_t>(state_[i * 2]) << 32) |
                     static_cast<uint64_t>(state_[i * 2 + 1]);
        }
        return out;
    }

  private:
    void compress(const uint8_t block[64]) noexcept {
        std::array<uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (std::size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + k_sha256_round[i] + w[i];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8> state_ = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    std::array<uint8_t, 64> buf_{};
    std::size_t buf_len_ = 0;
    uint64_t total_bytes_ = 0;
};

}  // namespace

std::array<uint64_t, 4> sha256_bytes(std::span<const uint8_t> data) noexcept {
    Sha256 h;
    if (!data.empty()) h.update(data.data(), data.size());
    return h.finish();
}

std::vector<tier::ImageDigest> compute_image_digests(std::span<const PromptImage> images,
                                                     const image::GridSpec& grid) {
    if (grid.tile_px <= 0) {
        throw std::invalid_argument("compute_image_digests: tile_px must be > 0");
    }
    std::vector<tier::ImageDigest> out;
    out.reserve(images.size());
    for (const PromptImage& img : images) {
        if (!img.rgb || img.height_px <= 0 || img.width_px <= 0 || img.token_pos < 0) {
            throw std::invalid_argument("compute_image_digests: invalid PromptImage metadata");
        }
        const std::size_t expected_bytes = static_cast<std::size_t>(img.height_px) *
                                           static_cast<std::size_t>(img.width_px) * 3;
        if (img.rgb->size() != expected_bytes) {
            throw std::invalid_argument("compute_image_digests: RGB buffer size mismatch");
        }
        const image::GridDims d = grid.dims(img.height_px, img.width_px);

        Sha256 h;
        h.update_u32_le(static_cast<uint32_t>(img.width_px));
        h.update_u32_le(static_cast<uint32_t>(img.height_px));
        h.update_u32_le(static_cast<uint32_t>(d.rows));
        h.update_u32_le(static_cast<uint32_t>(d.cols));
        h.update_u32_le(static_cast<uint32_t>(grid.tile_px));
        h.update_u32_le(static_cast<uint32_t>(grid.row_extra_tokens));
        h.update_u32_le(static_cast<uint32_t>(grid.image_extra_tokens));
        h.update_u32_le(static_cast<uint32_t>(grid.max_side_px));
        h.update_u32_le(static_cast<uint32_t>(grid.resize_policy));
        if (!img.rgb->empty()) {
            h.update(img.rgb->data(), img.rgb->size());
        }
        out.push_back(tier::ImageDigest{img.token_pos, d.tokens, h.finish()});
    }
    return out;
}

std::array<uint64_t, 4> compute_page_image_digest(int page_start_token, int page_tokens,
                                                  std::span<const tier::ImageDigest> images,
                                                  bool& has_image_out) noexcept {
    has_image_out = false;
    if (images.empty() || page_tokens <= 0) return {};

    const int64_t page_end = static_cast<int64_t>(page_start_token) + page_tokens;
    Sha256 h;
    bool found = false;
    for (const tier::ImageDigest& img : images) {
        if (img.token_count <= 0) continue;
        const int64_t img_end = static_cast<int64_t>(img.start_token) + img.token_count;
        if (img.start_token < page_end && img_end > page_start_token) {
            if (!found) {
                found = true;
                h.update_u32_le(static_cast<uint32_t>(page_start_token));
                h.update_u32_le(static_cast<uint32_t>(page_tokens));
            }
            h.update_u32_le(static_cast<uint32_t>(img.start_token));
            h.update_u32_le(static_cast<uint32_t>(img.token_count));
            for (uint64_t word : img.sha256) {
                h.update_u64_le(word);
            }
        }
    }
    if (!found) return {};
    has_image_out = true;
    return h.finish();
}

uint64_t kv_page_chain_hash(uint64_t parent_hash, uint64_t tenant_ns, bool has_image,
                            const std::array<uint64_t, 4>& image_digest,
                            std::span<const int32_t> tokens) noexcept {
    uint64_t h = math::splitmix64(parent_hash ^ tenant_ns);
    if (has_image) {
        h = math::splitmix64(h ^ 0xd1b54a32d192ed03ULL);
        for (uint64_t word : image_digest) {
            h = math::splitmix64(h ^ word);
        }
    }
    std::size_t i = 0;
    for (; i + 1 < tokens.size(); i += 2) {
        const uint64_t lo = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        const uint64_t hi = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 1]));
        h = math::splitmix64(h ^ (lo | (hi << 32)));
    }
    if (i < tokens.size()) {
        h = math::splitmix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])));
    }
    return h;
}

}  // namespace seppia
