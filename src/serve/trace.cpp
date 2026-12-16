#include "serve/trace.h"

#include "core/parse.h"

#include <algorithm>
#include <cstddef>
#include <random>
#include <span>

namespace seppia::serve {
namespace {

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    return -1;
}

bool parse_hex_bytes(std::string_view sv, std::span<uint8_t> out) noexcept {
    if (sv.size() != out.size() * 2) return false;
    for (std::size_t i = 0; i < out.size(); ++i) {
        const int hi = hex_nibble(sv[i * 2]);
        const int lo = hex_nibble(sv[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

bool all_zero(std::span<const uint8_t> bytes) noexcept {
    return std::all_of(bytes.begin(), bytes.end(), [](uint8_t b) { return b == 0; });
}

void fill_nonzero_random(std::span<uint8_t> out) {
    thread_local std::mt19937_64 rng{[] {
        std::random_device rd;
        std::seed_seq seq{rd(), rd(), rd(), rd()};
        return std::mt19937_64(seq);
    }()};
    do {
        for (std::size_t i = 0; i < out.size(); i += 8) {
            const uint64_t v = rng();
            const std::size_t take = std::min<std::size_t>(8, out.size() - i);
            for (std::size_t b = 0; b < take; ++b) {
                out[i + b] = static_cast<uint8_t>((v >> (b * 8)) & 0xFFu);
            }
        }
    } while (all_zero(out));
}

std::string to_hex(std::span<const uint8_t> bytes) {
    static constexpr char k_hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (const uint8_t b : bytes) {
        out.push_back(k_hex[(b >> 4) & 0x0Fu]);
        out.push_back(k_hex[b & 0x0Fu]);
    }
    return out;
}

}  // namespace

TraceContext parse_or_create_traceparent(std::string_view header) {
    TraceContext ctx{};
    const std::string_view h = parse::trim_ascii(header);
    bool ok = false;
    if (h.size() >= 55 && h[2] == '-' && h[35] == '-' && h[52] == '-') {
        uint8_t version = 0;
        uint8_t flags = 0;
        const bool len_ok = (h.size() == 55) || (h.size() > 55 && h[55] == '-');
        if (len_ok && parse_hex_bytes(h.substr(0, 2), std::span<uint8_t>(&version, 1)) &&
            version != 0xFFu && (version != 0x00u || h.size() == 55) &&
            parse_hex_bytes(h.substr(3, 32), ctx.trace_id) &&
            parse_hex_bytes(h.substr(36, 16), ctx.parent_span_id) &&
            parse_hex_bytes(h.substr(53, 2), std::span<uint8_t>(&flags, 1)) &&
            !all_zero(ctx.trace_id) && !all_zero(ctx.parent_span_id)) {
            ctx.trace_flags = flags;
            ctx.from_header = true;
            ok = true;
        }
    }
    if (!ok) {
        ctx = TraceContext{};
        fill_nonzero_random(ctx.trace_id);
        ctx.trace_flags = 0x01;
        ctx.from_header = false;
    }
    fill_nonzero_random(ctx.span_id);
    return ctx;
}

std::string trace_id_hex(const TraceContext& ctx) { return to_hex(ctx.trace_id); }

std::string span_id_hex(const TraceContext& ctx) { return to_hex(ctx.span_id); }

std::string format_traceparent(const TraceContext& ctx) {
    const uint8_t flags_arr[1] = {ctx.trace_flags};
    std::string out;
    out.reserve(55);
    out += "00-";
    out += to_hex(ctx.trace_id);
    out += '-';
    out += to_hex(ctx.span_id);
    out += '-';
    out += to_hex(flags_arr);
    return out;
}

}  // namespace seppia::serve
