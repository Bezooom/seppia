#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

namespace seppia::serve {

struct TraceContext {
    std::array<uint8_t, 16> trace_id{};
    std::array<uint8_t, 8> span_id{};
    std::array<uint8_t, 8> parent_span_id{};
    uint8_t trace_flags = 0x01;
    bool from_header = false;
};

static_assert(std::is_trivially_copyable_v<TraceContext> && !std::is_polymorphic_v<TraceContext>);

TraceContext parse_or_create_traceparent(std::string_view header);
std::string format_traceparent(const TraceContext& ctx);
std::string trace_id_hex(const TraceContext& ctx);
std::string span_id_hex(const TraceContext& ctx);

}  // namespace seppia::serve
