#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::text::unicode {

struct CodepointSpan {
  std::int32_t value = 0;
  std::size_t offset = 0;
  std::size_t length = 0;
};

CodepointSpan utf8_codepoint_at(std::string_view text, std::size_t offset, std::string_view context);
std::vector<CodepointSpan> utf8_codepoints(std::string_view text, std::string_view context);
std::string codepoint_to_utf8(std::int32_t codepoint);
void append_utf8(std::string& out, std::int32_t codepoint);

std::string utf8_lossy(std::string_view bytes);
bool is_valid_utf8(std::string_view bytes) noexcept;
std::size_t utf8_length(std::string_view text) noexcept;
std::size_t utf8_offset(std::string_view text, std::size_t index) noexcept;

bool is_decimal(std::int32_t codepoint) noexcept;
bool is_regex_space(std::int32_t codepoint) noexcept;
bool is_py_space(std::int32_t codepoint) noexcept;
bool is_py_printable(std::int32_t codepoint) noexcept;
int decimal_value(std::int32_t codepoint) noexcept;

std::string_view py_strip(std::string_view text);
std::string_view py_rstrip(std::string_view text);
std::string py_lower(std::string_view text);
std::string normalize_nfc(std::string_view raw_utf8);
std::string normalize_ngram_key(std::string_view raw_utf8);

}  // namespace seppia::text::unicode
