#include "models/common/exl3_helpers.h"

#include "core/check.h"

#include <cstdint>
#include <string>

namespace seppia::model {

bool has_exl3_module(const checkpoint::Bundle& bundle, std::string_view stem) {
    const std::string s(stem);
    return bundle.contains(s + ".trellis") && bundle.contains(s + ".suh") &&
           bundle.contains(s + ".svh");
}

weights::Exl3Codebook detect_exl3_codebook(const checkpoint::Bundle& bundle,
                                           std::string_view stem) {
    const std::string s(stem);
    if (bundle.contains(s + ".mcg")) return weights::Exl3Codebook::mcg;
    if (bundle.contains(s + ".mul1")) return weights::Exl3Codebook::mul1;
    return weights::Exl3Codebook::inst3;
}

int parse_exl3_trellis_bits(const checkpoint::TensorInfo& tr, int rows, int cols,
                            std::string_view tag) {
    SEPPIA_CHECK(rows > 0 && cols > 0 && (rows % 128) == 0 && (cols % 128) == 0,
                 "exl3 load: shape must be multiples of 128 for " + std::string(tag));
    SEPPIA_CHECK(tr.storage == weights::Storage::i16,
                 "exl3 load: trellis must be I16 for " + std::string(tag));
    SEPPIA_CHECK(tr.shape.size() == 3,
                 "exl3 load: trellis must be 3D [K/16, N/16, 16*bits] for " + std::string(tag));
    const int64_t kt = cols / 16;
    const int64_t nt = rows / 16;
    SEPPIA_CHECK(tr.shape[0] == kt && tr.shape[1] == nt && tr.shape[2] > 0 &&
                     (tr.shape[2] % 16) == 0,
                 "exl3 load: trellis shape mismatch for " + std::string(tag));
    const int bits = static_cast<int>(tr.shape[2] / 16);
    SEPPIA_CHECK(is_supported_exl3_bits(bits),
                 "exl3 load: unsupported bitrate " + std::to_string(bits) + " for " +
                     std::string(tag));
    const std::size_t expect_bytes = exl3_trellis_bytes(rows, cols, bits);
    SEPPIA_CHECK(tr.bytes == expect_bytes,
                 "exl3 load: trellis byte size mismatch for " + std::string(tag));
    return bits;
}

void check_exl3_vec(const checkpoint::TensorInfo& t, int expect_len, std::string_view tag) {
    SEPPIA_CHECK(t.storage == weights::Storage::f16,
                 "exl3 load: suh/svh must be F16 for " + std::string(tag));
    SEPPIA_CHECK(t.bytes == static_cast<std::size_t>(expect_len) * sizeof(uint16_t),
                 "exl3 load: suh/svh size mismatch for " + std::string(tag));
}

}  // namespace seppia::model
