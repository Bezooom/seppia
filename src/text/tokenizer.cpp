#include "text/tokenizer.h"

#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/math.h"
#include "core/os.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <limits>
#include <queue>
#include <stdexcept>

namespace seppia::text {
namespace {

using Json = nlohmann::json;
namespace uni = unicode;

constexpr std::string_view k_o200k_split_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_qwen2_split_pattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_cjk_num_stage0_pattern = "\\p{N}{1,3}";

constexpr std::int32_t k_gguf_token_control = 3;
constexpr std::int32_t k_gguf_token_user_defined = 4;
constexpr std::int32_t k_gguf_token_unused = 5;

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("tokenizer.json: unsupported ") + what);
}

bool has_type(const Json& v, const char* name) {
    return v.is_object() && v.contains("type") && v["type"] == name;
}

struct PipelineSpec {
    Tokenizer::SplitRule split_rule = Tokenizer::SplitRule::gpt4_o200k;
    bool nfc_normalize = false;
    bool ignore_merges = true;
};

PipelineSpec validate_pipeline(const Json& root, const Json& model) {
    PipelineSpec spec{};
    if (root.contains("normalizer") && !root["normalizer"].is_null()) {
        require(has_type(root["normalizer"], "NFC"), "normalizer (expected none or NFC)");
        spec.nfc_normalize = true;
    }
    const Json& pre = root.at("pre_tokenizer");
    require(has_type(pre, "Sequence") && pre.contains("pretokenizers") && pre["pretokenizers"].is_array(),
            "pre_tokenizer");
    const auto& pts = pre["pretokenizers"];
    Tokenizer::SplitRule rule = Tokenizer::SplitRule::gpt4_o200k;
    std::size_t bytes_idx = 1;
    if (pts.size() == 2) {
        const Json& split = pts[0];
        require(has_type(split, "Split") && split.contains("pattern") && split["pattern"].is_object() &&
                    split.value("behavior", std::string{}) == "Isolated" &&
                    split.value("invert", Json(false)) == false,
                "pre_tokenizer.Split");
        const std::string regex = split["pattern"].value("Regex", std::string{});
        if (regex == k_qwen2_split_pattern) {
            rule = Tokenizer::SplitRule::qwen2;
        } else {
            require(regex == k_o200k_split_pattern, "pre_tokenizer.Split");
        }
    } else if (pts.size() == 4) {
        for (std::size_t i = 0; i < 3; ++i) {
            const Json& split = pts[i];
            require(has_type(split, "Split") && split.contains("pattern") &&
                        split["pattern"].is_object() &&
                        split.value("behavior", std::string{}) == "Isolated" &&
                        split.value("invert", Json(false)) == false &&
                        split["pattern"].contains("Regex") && split["pattern"]["Regex"].is_string(),
                    "pre_tokenizer.Split");
        }
        const std::string regex0 = pts[0]["pattern"].value("Regex", std::string{});
        require(regex0 == k_cjk_num_stage0_pattern, "pre_tokenizer.Split");
        rule = Tokenizer::SplitRule::cjk_numeric_v1;
        bytes_idx = 3;
    } else {
        require(false, "pre_tokenizer");
    }
    const Json& bytes = pts[bytes_idx];
    require(has_type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
                bytes.value("use_regex", Json(true)) == false,
            "pre_tokenizer.ByteLevel");
    require(has_type(root.at("decoder"), "ByteLevel"), "decoder");
    require(has_type(model, "BPE"), "model.type");
    if (model.contains("ignore_merges") && !model["ignore_merges"].is_null()) {
        require(model["ignore_merges"].is_boolean(), "model.ignore_merges");
        spec.ignore_merges = model["ignore_merges"].get<bool>();
    } else {
        spec.ignore_merges = false;
    }
    require(model.value("byte_fallback", Json(false)) == false, "model.byte_fallback");
    require(!model.contains("dropout") || model["dropout"].is_null(), "model.dropout");
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
    }
    spec.split_rule = rule;
    return spec;
}

std::array<std::int32_t, 256> byte_to_codepoint() noexcept {
    std::array<std::int32_t, 256> map{};
    std::int32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        map[static_cast<std::size_t>(b)] = visible ? b : next++;
    }
    return map;
}

std::unordered_map<std::int32_t, char> build_byte_decoder(const std::array<std::int32_t, 256>& b2c) {
    std::unordered_map<std::int32_t, char> decoder;
    decoder.reserve(256);
    for (int b = 0; b < 256; ++b) decoder.emplace(b2c[static_cast<std::size_t>(b)], static_cast<char>(b));
    return decoder;
}

bool try_byte_level_to_bytes(std::string_view token, const std::unordered_map<std::int32_t, char>& decoder,
                             std::string& out) {
    out.clear();
    out.reserve(token.size());
    for (std::size_t off = 0; off < token.size();) {
        const uni::CodepointSpan cp = uni::utf8_codepoint_at(token, off, "tokenizer vocabulary");
        const auto it = decoder.find(cp.value);
        if (it == decoder.end()) return false;
        out.push_back(it->second);
        off += cp.length;
    }
    return true;
}

std::string byte_level_to_bytes(std::string_view token, const std::unordered_map<std::int32_t, char>& decoder) {
    std::string bytes;
    if (!try_byte_level_to_bytes(token, decoder, bytes)) {
        throw std::invalid_argument("tokenizer vocabulary token outside the byte-level alphabet");
    }
    return bytes;
}

std::uint64_t pair_key(std::int32_t left, std::int32_t right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) | static_cast<std::uint32_t>(right);
}

enum : std::uint16_t {
    k_lu = 1,
    k_ll = 2,
    k_lt = 4,
    k_lm = 8,
    k_lo = 16,
    k_m = 32,
    k_n = 64,
    k_space = 128,
    k_crlf = 256,
    k_blank = 512,
    k_slash = 1024,
    k_punct_sym = 2048,
    k_ascii_punct = 4096,
    k_ascii_alpha = 8192,
    k_cjk_kana = 16384,
};
constexpr std::uint16_t k_letter = k_lu | k_ll | k_lt | k_lm | k_lo;

bool is_cjk_or_kana(std::int32_t cp) noexcept {
    return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x309F) ||
           (cp >= 0x30A0 && cp <= 0x30FF);
}

bool is_ascii_punct(std::int32_t cp) noexcept {
    return (cp >= 0x21 && cp <= 0x2F) || (cp >= 0x3A && cp <= 0x40) ||
           (cp >= 0x5B && cp <= 0x60) || (cp >= 0x7B && cp <= 0x7E);
}

std::uint16_t classify(std::int32_t cp) noexcept {
    std::uint16_t m = 0;
    switch (utf8proc_category(cp)) {
        case UTF8PROC_CATEGORY_LU: m |= k_lu; break;
        case UTF8PROC_CATEGORY_LL: m |= k_ll; break;
        case UTF8PROC_CATEGORY_LT: m |= k_lt; break;
        case UTF8PROC_CATEGORY_LM: m |= k_lm; break;
        case UTF8PROC_CATEGORY_LO: m |= k_lo; break;
        case UTF8PROC_CATEGORY_MN:
        case UTF8PROC_CATEGORY_MC:
        case UTF8PROC_CATEGORY_ME: m |= k_m; break;
        case UTF8PROC_CATEGORY_ND:
        case UTF8PROC_CATEGORY_NL:
        case UTF8PROC_CATEGORY_NO: m |= k_n; break;
        case UTF8PROC_CATEGORY_PC:
        case UTF8PROC_CATEGORY_PD:
        case UTF8PROC_CATEGORY_PS:
        case UTF8PROC_CATEGORY_PE:
        case UTF8PROC_CATEGORY_PI:
        case UTF8PROC_CATEGORY_PF:
        case UTF8PROC_CATEGORY_PO:
        case UTF8PROC_CATEGORY_SM:
        case UTF8PROC_CATEGORY_SC:
        case UTF8PROC_CATEGORY_SK:
        case UTF8PROC_CATEGORY_SO: m |= k_punct_sym; break;
        default: break;
    }
    if (uni::is_regex_space(cp)) m |= k_space;
    if (cp == '\r' || cp == '\n') m |= k_crlf;
    if (cp == ' ') m |= k_blank;
    if (cp == '/') m |= k_slash;
    if (is_ascii_punct(cp)) m |= k_ascii_punct;
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) m |= k_ascii_alpha;
    if (is_cjk_or_kana(cp)) m |= k_cjk_kana;
    return m;
}

using ClassPred = bool (*)(std::uint16_t) noexcept;
bool c_prefix(std::uint16_t m) noexcept { return !(m & (k_crlf | k_letter | k_n)); }
bool c_upper(std::uint16_t m) noexcept { return (m & (k_lu | k_lt | k_lm | k_lo | k_m)) != 0; }
bool c_lower(std::uint16_t m) noexcept { return (m & (k_ll | k_lm | k_lo | k_m)) != 0; }
bool c_letter_mark(std::uint16_t m) noexcept { return (m & (k_letter | k_m)) != 0; }
bool c_number(std::uint16_t m) noexcept { return (m & k_n) != 0; }
bool c_blank(std::uint16_t m) noexcept { return (m & k_blank) != 0; }
bool c_symbol(std::uint16_t m) noexcept { return !(m & (k_space | k_letter | k_n)); }
bool c_symbol_no_mark(std::uint16_t m) noexcept { return !(m & (k_space | k_letter | k_m | k_n)); }
bool c_crlf_slash(std::uint16_t m) noexcept { return (m & (k_crlf | k_slash)) != 0; }
bool c_crlf(std::uint16_t m) noexcept { return (m & k_crlf) != 0; }
bool c_space(std::uint16_t m) noexcept { return (m & k_space) != 0; }
bool c_punct_sym(std::uint16_t m) noexcept { return (m & k_punct_sym) != 0; }
bool c_ascii_punct(std::uint16_t m) noexcept { return (m & k_ascii_punct) != 0; }
bool c_ascii_alpha(std::uint16_t m) noexcept { return (m & k_ascii_alpha) != 0; }
bool c_cjk_kana(std::uint16_t m) noexcept { return (m & k_cjk_kana) != 0; }
bool c_non_crlf_l_p_s(std::uint16_t m) noexcept { return !(m & (k_crlf | k_letter | k_punct_sym)); }

struct Element {
    ClassPred pred;
    std::size_t min;
    std::size_t max;
};
constexpr std::size_t k_many = std::numeric_limits<std::size_t>::max();

struct TextView {
    const std::vector<std::int32_t>& cps;
    const std::vector<std::uint16_t>& cls;
};

bool match_elements(const TextView& t, std::span<const Element> elems, std::size_t pos, bool not_followed_by_nonspace,
                    std::size_t& end) noexcept {
    if (elems.empty()) {
        if (not_followed_by_nonspace && pos < t.cls.size() && !c_space(t.cls[pos])) return false;
        end = pos;
        return true;
    }
    const Element& e = elems.front();
    std::size_t n = 0;
    while (n < e.max && pos + n < t.cls.size() && e.pred(t.cls[pos + n])) ++n;
    if (n < e.min) return false;
    for (std::size_t k = n + 1; k-- > e.min;) {
        if (match_elements(t, elems.subspan(1), pos + k, not_followed_by_nonspace, end)) return true;
    }
    return false;
}

std::size_t contraction(const TextView& t, std::size_t pos) noexcept {
    const auto& c = t.cps;
    if (pos >= c.size() || c[pos] != '\'') return pos;
    const auto is = [&](std::size_t i, char lower) noexcept {
        if (i >= c.size()) return false;
        const std::int32_t v = c[i];
        if (v == lower || v == lower - 32) return true;
        return lower == 's' && v == 0x17F;
    };
    if (is(pos + 1, 's') || is(pos + 1, 't') || is(pos + 1, 'm') || is(pos + 1, 'd')) return pos + 2;
    if (is(pos + 1, 'r') && is(pos + 2, 'e')) return pos + 3;
    if (is(pos + 1, 'v') && is(pos + 2, 'e')) return pos + 3;
    if (is(pos + 1, 'l') && is(pos + 2, 'l')) return pos + 3;
    return pos;
}

bool match_elements_bounded(const TextView& t, std::span<const Element> elems, std::size_t pos,
                            std::size_t limit, bool not_followed_by_nonspace,
                            std::size_t& end) noexcept {
    if (elems.empty()) {
        if (not_followed_by_nonspace && pos < limit && !c_space(t.cls[pos])) return false;
        end = pos;
        return true;
    }
    const Element& e = elems.front();
    std::size_t n = 0;
    while (n < e.max && pos + n < limit && e.pred(t.cls[pos + n])) ++n;
    if (n < e.min) return false;
    for (std::size_t k = n + 1; k-- > e.min;) {
        if (match_elements_bounded(t, elems.subspan(1), pos + k, limit, not_followed_by_nonspace,
                                   end)) {
            return true;
        }
    }
    return false;
}

std::size_t cjk_stage3_end(const TextView& t, std::size_t pos, std::size_t limit) noexcept {
    static constexpr Element k_p1[] = {{c_ascii_punct, 1, 1}, {c_ascii_alpha, 1, k_many}};
    static constexpr Element k_p2[] = {{c_non_crlf_l_p_s, 0, 1}, {c_letter_mark, 1, k_many}};
    static constexpr Element k_p3[] = {{c_blank, 0, 1}, {c_punct_sym, 1, k_many}, {c_crlf, 0, k_many}};
    static constexpr Element k_p4[] = {{c_space, 0, k_many}, {c_crlf, 1, k_many}};
    static constexpr Element k_p5[] = {{c_space, 1, k_many}};
    std::size_t end = pos;
    if (match_elements_bounded(t, k_p1, pos, limit, false, end)) return end;
    if (match_elements_bounded(t, k_p2, pos, limit, false, end)) return end;
    if (match_elements_bounded(t, k_p3, pos, limit, false, end)) return end;
    if (match_elements_bounded(t, k_p4, pos, limit, false, end)) return end;
    if (match_elements_bounded(t, k_p5, pos, limit, true, end)) return end;
    if (match_elements_bounded(t, k_p5, pos, limit, false, end)) return end;
    return pos + 1;
}

std::size_t piece_end(const TextView& t, std::size_t pos, Tokenizer::SplitRule rule) noexcept {
    static constexpr Element k_a5[] = {{c_space, 0, k_many}, {c_crlf, 1, k_many}};
    static constexpr Element k_a6[] = {{c_space, 1, k_many}};
    std::size_t end = pos;
    if (rule == Tokenizer::SplitRule::qwen2) {
        static constexpr Element k_q1[] = {{c_prefix, 0, 1}, {c_letter_mark, 1, k_many}};
        static constexpr Element k_q2[] = {{c_number, 1, 1}};
        static constexpr Element k_q3[] = {{c_blank, 0, 1}, {c_symbol_no_mark, 1, k_many}, {c_crlf, 0, k_many}};
        const std::size_t c_end = contraction(t, pos);
        if (c_end > pos) return c_end;
        if (match_elements(t, k_q1, pos, false, end)) return end;
        if (match_elements(t, k_q2, pos, false, end)) return end;
        if (match_elements(t, k_q3, pos, false, end)) return end;
    } else if (rule == Tokenizer::SplitRule::tekken_v15) {
        static constexpr Element k_t1[] = {{c_prefix, 0, 1}, {c_upper, 0, k_many}, {c_lower, 1, k_many}};
        static constexpr Element k_t2[] = {{c_prefix, 0, 1}, {c_upper, 1, k_many}, {c_lower, 0, k_many}};
        static constexpr Element k_t4[] = {{c_blank, 0, 1}, {c_symbol, 1, k_many}, {c_crlf_slash, 0, k_many}};
        if (match_elements(t, k_t1, pos, false, end)) return end;
        if (match_elements(t, k_t2, pos, false, end)) return end;
        if (c_number(t.cls[pos])) {
            std::size_t run = pos + 1;
            while (run < t.cls.size() && c_number(t.cls[run])) ++run;
            const std::size_t rem = (run - pos) % 3u;
            return pos + (rem == 0u ? 3u : rem);
        }
        if (match_elements(t, k_t4, pos, false, end)) return end;
    } else {
        static constexpr Element k_a1[] = {{c_prefix, 0, 1}, {c_upper, 0, k_many}, {c_lower, 1, k_many}};
        static constexpr Element k_a2[] = {{c_prefix, 0, 1}, {c_upper, 1, k_many}, {c_lower, 0, k_many}};
        static constexpr Element k_a3[] = {{c_number, 1, 3}};
        static constexpr Element k_a4[] = {{c_blank, 0, 1}, {c_symbol, 1, k_many}, {c_crlf_slash, 0, k_many}};
        if (match_elements(t, k_a1, pos, false, end)) return contraction(t, end);
        if (match_elements(t, k_a2, pos, false, end)) return contraction(t, end);
        if (match_elements(t, k_a3, pos, false, end)) return end;
        if (match_elements(t, k_a4, pos, false, end)) return end;
    }
    if (match_elements(t, k_a5, pos, false, end)) return end;
    if (match_elements(t, k_a6, pos, true, end)) return end;
    if (match_elements(t, k_a6, pos, false, end)) return end;
    return pos + 1;
}

struct BpeNode {
    std::int32_t symbol = -1;
    std::int32_t previous = -1;
    std::int32_t next = -1;
    std::uint32_t generation = 0;
    bool live = true;
};

struct BpeCandidate {
    std::int32_t rank = 0;
    std::int32_t left = -1;
    std::int32_t right = -1;
    std::int32_t result = -1;
    std::uint32_t left_generation = 0;
    std::uint32_t right_generation = 0;
};

struct LaterBpeCandidate {
    bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) return lhs.rank > rhs.rank;
        return lhs.left > rhs.left;
    }
};

std::optional<std::int32_t> read_gguf_token_id(const gguf::File& file, std::string_view key, std::size_t vocab_size) {
    if (const auto u = file.kv_u64(key)) {
        if (*u >= vocab_size) throw std::invalid_argument("gguf: out-of-range " + std::string(key));
        return static_cast<std::int32_t>(*u);
    }
    if (const auto i = file.kv_i64(key)) {
        if (*i < 0 || static_cast<std::size_t>(*i) >= vocab_size) {
            throw std::invalid_argument("gguf: out-of-range " + std::string(key));
        }
        return static_cast<std::int32_t>(*i);
    }
    return std::nullopt;
}

std::vector<std::int32_t> read_gguf_token_types(const gguf::File& file, std::size_t expected_count) {
    if (const auto* i32 = file.kv_i32_array("tokenizer.ggml.token_type")) {
        if (i32->size() != expected_count) {
            throw std::invalid_argument("gguf: tokenizer.ggml.token_type length mismatch");
        }
        return *i32;
    }
    if (const auto* arr = file.kv_array("tokenizer.ggml.token_type")) {
        if (const auto* u32 = std::get_if<std::vector<std::uint32_t>>(&arr->data)) {
            if (u32->size() != expected_count) {
                throw std::invalid_argument("gguf: tokenizer.ggml.token_type length mismatch");
            }
            std::vector<std::int32_t> out(u32->size());
            for (std::size_t i = 0; i < u32->size(); ++i) out[i] = static_cast<std::int32_t>((*u32)[i]);
            return out;
        }
        throw std::invalid_argument("gguf: tokenizer.ggml.token_type must be an integer array");
    }
    return {};
}

void insert_merge_pair(BpeMergeTable& merges, const StringIdMap& by_symbol, std::string_view left,
                       std::string_view right, std::string& merged, std::int32_t rank,
                       const char* prefix) {
    merged.clear();
    merged.reserve(left.size() + right.size());
    merged.append(left);
    merged.append(right);
    const auto l = by_symbol.find(left);
    const auto r = by_symbol.find(right);
    const auto m = by_symbol.find(std::string_view(merged));
    if (l == by_symbol.end() || r == by_symbol.end() || m == by_symbol.end()) {
        throw std::invalid_argument(std::string(prefix) + "merge references a symbol outside the vocabulary");
    }
    if (!merges.insert(pair_key(l->second, r->second), rank, m->second)) {
        throw std::invalid_argument(std::string(prefix) + "duplicate merge");
    }
}

void populate_byte_ids(std::array<std::int32_t, 256>& byte_ids, const StringIdMap& by_symbol,
                       const std::array<std::int32_t, 256>& b2c, const char* prefix) {
    for (int b = 0; b < 256; ++b) {
        const std::string sym = uni::codepoint_to_utf8(b2c[static_cast<std::size_t>(b)]);
        const auto it = by_symbol.find(std::string_view(sym));
        if (it == by_symbol.end()) throw std::invalid_argument(std::string(prefix) + "byte token missing");
        byte_ids[static_cast<std::size_t>(b)] = it->second;
    }
}

constexpr std::int32_t k_max_tiktoken_id = 16 * 1024 * 1024;

std::int32_t parse_nonneg_id(std::string_view src, const char* err) {
    if (src.empty()) throw std::invalid_argument(err);
    std::int64_t v = 0;
    for (char ch : src) {
        if (ch < '0' || ch > '9') throw std::invalid_argument(err);
        v = v * 10 + (ch - '0');
        if (v > k_max_tiktoken_id) throw std::invalid_argument(err);
    }
    return static_cast<std::int32_t>(v);
}

std::string decode_base64_bytes(std::string_view src) {
    if (src.empty() || (src.size() & 3u) == 1u) {
        throw std::invalid_argument("tiktoken.model: invalid base64 token");
    }
    auto val = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::string out;
    out.reserve((src.size() * 3u) / 4u);
    std::uint32_t buf = 0;
    int bits = 0;
    int pad_count = 0;
    for (unsigned char ch : src) {
        if (ch == '=') {
            if (++pad_count > 2) throw std::invalid_argument("tiktoken.model: invalid base64 token");
            continue;
        }
        const int v = val(ch);
        if (v < 0 || pad_count > 0) throw std::invalid_argument("tiktoken.model: invalid base64 token");
        buf = (buf << 6) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((buf >> bits) & 0xFFu));
        }
    }
    if (out.empty()) throw std::invalid_argument("tiktoken.model: empty base64 token");
    return out;
}

std::string extract_config_token(const Json& cfg, const char* key) {
    if (!cfg.is_object() || !cfg.contains(key)) return {};
    const Json& v = cfg[key];
    if (v.is_string()) return v.get<std::string>();
    if (v.is_object() && v.contains("content") && v["content"].is_string()) {
        return v["content"].get<std::string>();
    }
    return {};
}

}

void BpeMergeTable::reset(std::size_t rule_count) {
    std::size_t capacity = 1;
    while (capacity < rule_count * 2U) capacity <<= 1U;
    slots_.assign(capacity, Entry{});
    mask_ = capacity - 1U;
}

bool BpeMergeTable::insert(std::uint64_t key, int32_t rank, int32_t result) {
    std::uint64_t index = math::splitmix64(key) & mask_;
    while (slots_[index].result >= 0) {
        if (slots_[index].key == key) return false;
        index = (index + 1U) & mask_;
    }
    slots_[index] = Entry{key, rank, result};
    return true;
}

void Tokenizer::finalize_added_candidates() {
    for (std::size_t i = 0; i < added_tokens_.size(); ++i) {
        added_candidates_[static_cast<unsigned char>(added_tokens_[i].content.front())].push_back(i);
    }
    for (auto& candidates : added_candidates_) {
        std::stable_sort(candidates.begin(), candidates.end(), [&](std::size_t a, std::size_t b) {
            return added_tokens_[a].content.size() > added_tokens_[b].content.size();
        });
    }
}

Tokenizer Tokenizer::load(const std::filesystem::path& model_path) {
    const std::filesystem::path resolved = checkpoint::resolve_model_path(model_path);
    if (auto pg = checkpoint::open_primary_gguf(resolved)) {
        return from_gguf(*pg);
    }
    if (const auto tok_json = checkpoint::read_optional_meta_text(resolved, "tokenizer.json")) {
        return from_json(*tok_json);
    }
    if (const auto tekken = checkpoint::read_optional_meta_text(resolved, "tekken.json")) {
        return from_tekken(*tekken);
    }
    if (const auto tiktoken = checkpoint::read_optional_meta_text(resolved, "tiktoken.model")) {
        const std::string cfg =
            checkpoint::read_optional_meta_text(resolved, "tokenizer_config.json").value_or("");
        return from_tiktoken(*tiktoken, cfg);
    }
    const std::filesystem::path dir =
        std::filesystem::is_directory(resolved) ? resolved : resolved.parent_path();
    return from_json(os::read_text(dir / "tokenizer.json"));
}

Tokenizer Tokenizer::from_tekken(std::string_view tekken_json) {
    const Json root = Json::parse(tekken_json);
    if (!root.is_object() || !root.contains("config") || !root["config"].is_object() ||
        !root.contains("vocab") || !root["vocab"].is_array()) {
        throw std::invalid_argument("tekken.json: missing config or vocab");
    }
    const Json& cfg = root["config"];
    const std::int32_t num_special = cfg.value("default_num_special_tokens", 1000);
    if (num_special < 0 || num_special > k_max_tiktoken_id) {
        throw std::invalid_argument("tekken.json: invalid default_num_special_tokens");
    }
    const Json& vocab = root["vocab"];
    if (vocab.empty()) throw std::invalid_argument("tekken.json: empty vocab");

    std::int32_t max_id = num_special - 1;
    if (cfg.contains("num_vocab_tokens") && cfg["num_vocab_tokens"].is_number_integer()) {
        const auto nvt = cfg["num_vocab_tokens"].get<std::int64_t>();
        if (nvt <= 0 || nvt > k_max_tiktoken_id) {
            throw std::invalid_argument("tekken.json: invalid num_vocab_tokens");
        }
        max_id = std::max(max_id, static_cast<std::int32_t>(nvt - 1));
    }

    std::vector<std::pair<std::int32_t, std::string>> vocab_entries;
    vocab_entries.reserve(vocab.size());
    for (const Json& item : vocab) {
        if (!item.is_object() || !item.contains("rank") || !item["rank"].is_number_integer() ||
            !item.contains("token_bytes") || !item["token_bytes"].is_string()) {
            throw std::invalid_argument("tekken.json: malformed vocab entry");
        }
        const auto rank = item["rank"].get<std::int64_t>();
        if (rank < 0 || rank > k_max_tiktoken_id - num_special) {
            throw std::invalid_argument("tekken.json: invalid vocab rank");
        }
        const auto id = static_cast<std::int32_t>(rank + num_special);
        std::string bytes = decode_base64_bytes(item["token_bytes"].get_ref<const std::string&>());
        max_id = std::max(max_id, id);
        vocab_entries.emplace_back(id, std::move(bytes));
    }

    std::vector<AddedToken> parsed_specials;
    if (root.contains("special_tokens")) {
        if (!root["special_tokens"].is_array()) {
            throw std::invalid_argument("tekken.json: special_tokens must be an array");
        }
        for (const Json& item : root["special_tokens"]) {
            if (!item.is_object() || !item.contains("rank") || !item["rank"].is_number_integer() ||
                !item.contains("token_str") || !item["token_str"].is_string()) {
                throw std::invalid_argument("tekken.json: malformed special_tokens entry");
            }
            const auto rank = item["rank"].get<std::int64_t>();
            if (rank < 0 || rank >= num_special) {
                throw std::invalid_argument("tekken.json: special token rank out of range");
            }
            AddedToken t;
            t.id = static_cast<std::int32_t>(rank);
            t.content = item["token_str"].get<std::string>();
            t.special = item.value("is_control", true);
            if (t.content.empty()) continue;
            parsed_specials.push_back(std::move(t));
        }
    }

    const auto size = static_cast<std::size_t>(max_id + 1);
    Tokenizer tok;
    tok.rank_bpe_ = true;
    tok.split_rule_ = SplitRule::tekken_v15;
    tok.pre_tokenizer_ = "tekken";
    tok.token_bytes_.assign(size, {});
    tok.special_.assign(size, false);
    tok.added_.assign(size, false);
    for (std::int32_t id = 0; id < num_special && static_cast<std::size_t>(id) < size; ++id) {
        tok.special_[static_cast<std::size_t>(id)] = true;
    }

    std::vector<bool> present(size, false);
    tok.vocab_by_bytes_.reserve(vocab_entries.size());
    std::array<bool, 256> seen_byte{};

    for (auto& [id, bytes] : vocab_entries) {
        const auto idx = static_cast<std::size_t>(id);
        if (present[idx]) throw std::invalid_argument("tekken.json: duplicate vocab rank");
        present[idx] = true;
        if (bytes.size() == 1) {
            const auto b = static_cast<unsigned char>(bytes[0]);
            tok.byte_ids_[b] = id;
            seen_byte[b] = true;
        }
        if (!tok.vocab_by_bytes_.emplace(bytes, id).second) {
            throw std::invalid_argument("tekken.json: duplicate vocab bytes");
        }
        tok.token_bytes_[idx] = std::move(bytes);
    }
    for (int b = 0; b < 256; ++b) {
        if (!seen_byte[static_cast<std::size_t>(b)]) {
            throw std::invalid_argument("tekken.json: byte token missing");
        }
    }

    for (AddedToken& t : parsed_specials) {
        const auto idx = static_cast<std::size_t>(t.id);
        if (present[idx]) throw std::invalid_argument("tekken.json: duplicate special token rank");
        present[idx] = true;
        tok.token_bytes_[idx] = t.content;
        tok.special_[idx] = t.special;
        tok.added_[idx] = true;
        tok.added_by_content_.emplace(t.content, t.id);
        tok.max_added_bytes_ = std::max(tok.max_added_bytes_, t.content.size());
        tok.added_tokens_.push_back(std::move(t));
    }
    tok.finalize_added_candidates();

    if (const auto bos = tok.token_id("<s>")) tok.bos_id_ = *bos;
    if (const auto eos = tok.token_id("</s>")) tok.eos_id_ = *eos;
    return tok;
}

Tokenizer Tokenizer::from_tiktoken(std::string_view tiktoken_model,
                                   std::string_view tokenizer_config_json) {
    Tokenizer tok;
    tok.rank_bpe_ = true;
    tok.split_rule_ = SplitRule::qwen2;

    std::vector<std::pair<std::int32_t, std::string>> base_entries;
    base_entries.reserve(std::min<std::size_t>(tiktoken_model.size() / 6u + 1u, 262144u));
    std::int32_t max_id = -1;
    for (std::size_t pos = 0; pos < tiktoken_model.size();) {
        std::size_t end = tiktoken_model.find('\n', pos);
        if (end == std::string_view::npos) end = tiktoken_model.size();
        std::string_view line = tiktoken_model.substr(pos, end - pos);
        pos = (end < tiktoken_model.size()) ? end + 1 : end;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) continue;
        const std::size_t sp = line.find(' ');
        if (sp == std::string_view::npos || sp == 0 || sp + 1 >= line.size()) {
            throw std::invalid_argument("tiktoken.model: malformed line");
        }
        const std::int32_t rank = parse_nonneg_id(line.substr(sp + 1), "tiktoken.model: invalid rank");
        base_entries.emplace_back(rank, decode_base64_bytes(line.substr(0, sp)));
        max_id = std::max(max_id, rank);
    }
    if (base_entries.empty()) throw std::invalid_argument("tiktoken.model: empty vocabulary");

    Json cfg;
    std::vector<AddedToken> parsed_added;
    if (!tokenizer_config_json.empty()) {
        cfg = Json::parse(tokenizer_config_json);
        if (cfg.is_object()) {
            if (cfg.contains("pretokenize_regex") && cfg["pretokenize_regex"].is_string()) {
                const std::string& regex = cfg["pretokenize_regex"].get_ref<const std::string&>();
                if (regex == k_o200k_split_pattern) {
                    tok.split_rule_ = SplitRule::gpt4_o200k;
                } else if (regex == k_qwen2_split_pattern) {
                    tok.split_rule_ = SplitRule::qwen2;
                }
            }
            if (cfg.contains("added_tokens_decoder") && cfg["added_tokens_decoder"].is_object()) {
                for (const auto& item : cfg["added_tokens_decoder"].items()) {
                    const Json& a = item.value();
                    AddedToken t;
                    t.id = parse_nonneg_id(item.key(), "tokenizer_config.json: invalid added token id");
                    t.content = a.at("content").get<std::string>();
                    t.special = a.contains("special") && a["special"].is_boolean() &&
                                a["special"].get<bool>();
                    if (t.content.empty()) continue;
                    max_id = std::max(max_id, t.id);
                    parsed_added.push_back(std::move(t));
                }
            }
        }
    }

    const auto size = static_cast<std::size_t>(max_id + 1);
    tok.token_bytes_.assign(size, {});
    tok.special_.assign(size, false);
    tok.added_.assign(size, false);
    std::vector<bool> present(size, false);
    tok.vocab_by_bytes_.reserve(base_entries.size());
    std::array<bool, 256> seen_byte{};

    for (auto& [rank, bytes] : base_entries) {
        const auto idx = static_cast<std::size_t>(rank);
        if (present[idx]) throw std::invalid_argument("tiktoken.model: duplicate rank");
        present[idx] = true;
        if (bytes.size() == 1) {
            const auto b = static_cast<unsigned char>(bytes[0]);
            tok.byte_ids_[b] = rank;
            seen_byte[b] = true;
        }
        if (!tok.vocab_by_bytes_.emplace(bytes, rank).second) {
            throw std::invalid_argument("tiktoken.model: duplicate token bytes");
        }
        tok.token_bytes_[idx] = std::move(bytes);
    }
    for (int b = 0; b < 256; ++b) {
        if (!seen_byte[static_cast<std::size_t>(b)]) {
            throw std::invalid_argument("tiktoken.model: byte token missing");
        }
    }

    for (AddedToken& t : parsed_added) {
        const auto idx = static_cast<std::size_t>(t.id);
        if (present[idx]) throw std::invalid_argument("tokenizer_config.json: added token overlaps vocabulary");
        present[idx] = true;
        tok.token_bytes_[idx] = t.content;
        tok.special_[idx] = t.special;
        tok.added_[idx] = true;
        tok.added_by_content_.emplace(t.content, t.id);
        tok.max_added_bytes_ = std::max(tok.max_added_bytes_, t.content.size());
        tok.added_tokens_.push_back(std::move(t));
    }
    tok.finalize_added_candidates();

    if (cfg.is_object()) {
        if (const std::string bos = extract_config_token(cfg, "bos_token"); !bos.empty()) {
            tok.bos_id_ = tok.token_id(bos);
        }
        if (const std::string eos = extract_config_token(cfg, "eos_token"); !eos.empty()) {
            tok.eos_id_ = tok.token_id(eos);
        }
    }
    return tok;
}

Tokenizer Tokenizer::from_json(std::string_view tokenizer_json) {
    const Json root = Json::parse(tokenizer_json);
    const Json& model = root.at("model");
    const PipelineSpec spec = validate_pipeline(root, model);

    const auto b2c = byte_to_codepoint();
    const auto byte_decoder = build_byte_decoder(b2c);

    Tokenizer tok;
    tok.split_rule_ = spec.split_rule;
    tok.nfc_normalize_ = spec.nfc_normalize;
    tok.ignore_merges_ = spec.ignore_merges;
    const Json& vocab = model.at("vocab");
    StringIdMap by_symbol;
    by_symbol.reserve(vocab.size());
    std::int32_t max_id = -1;
    for (const auto& item : vocab.items()) {
        const auto id = item.value().get<std::int32_t>();
        if (id < 0) throw std::invalid_argument("tokenizer.json: negative vocabulary id");
        if (!by_symbol.emplace(item.key(), id).second) throw std::invalid_argument("tokenizer.json: duplicate token");
        max_id = std::max(max_id, id);
    }
    for (const Json& a : root.at("added_tokens")) max_id = std::max(max_id, a.at("id").get<std::int32_t>());
    const auto size = static_cast<std::size_t>(max_id + 1);
    tok.token_bytes_.assign(size, {});
    tok.special_.assign(size, false);
    tok.added_.assign(size, false);
    std::vector<bool> present(size, false);
    tok.vocab_by_bytes_.reserve(by_symbol.size());
    for (const auto& [symbol, id] : by_symbol) {
        if (present[static_cast<std::size_t>(id)]) throw std::invalid_argument("tokenizer.json: duplicate vocabulary id");
        present[static_cast<std::size_t>(id)] = true;
        std::string bytes = byte_level_to_bytes(symbol, byte_decoder);
        tok.vocab_by_bytes_.emplace(bytes, id);
        tok.token_bytes_[static_cast<std::size_t>(id)] = std::move(bytes);
    }

    for (const Json& a : root.at("added_tokens")) {
        AddedToken t;
        t.id = a.at("id").get<std::int32_t>();
        t.content = a.at("content").get<std::string>();
        t.special = a.at("special").get<bool>();
        if (t.content.empty() || a.value("single_word", false) || a.value("lstrip", false) ||
            a.value("rstrip", false) || a.value("normalized", false)) {
            throw std::invalid_argument("tokenizer.json: unsupported added token " + t.content);
        }
        const auto index = static_cast<std::size_t>(t.id);
        if (present[index]) throw std::invalid_argument("tokenizer.json: added token overlaps the vocabulary");
        present[index] = true;
        tok.token_bytes_[index] = t.content;
        tok.special_[index] = t.special;
        tok.added_[index] = true;
        tok.added_by_content_.emplace(t.content, t.id);
        tok.max_added_bytes_ = std::max(tok.max_added_bytes_, t.content.size());
        tok.added_tokens_.push_back(std::move(t));
    }
    tok.finalize_added_candidates();

    const Json& merges = model.at("merges");
    tok.merges_.reset(merges.size());
    std::string merged;
    std::int32_t rank = 0;
    for (const Json& item : merges) {
        std::string_view left;
        std::string_view right;
        if (item.is_array() && item.size() == 2) {
            left = item[0].get_ref<const std::string&>();
            right = item[1].get_ref<const std::string&>();
        } else {
            const std::string_view pair = item.get_ref<const std::string&>();
            const std::size_t space = pair.find(' ');
            if (space == std::string_view::npos) throw std::invalid_argument("tokenizer.json: malformed merge");
            left = pair.substr(0, space);
            right = pair.substr(space + 1);
        }
        insert_merge_pair(tok.merges_, by_symbol, left, right, merged, rank++, "tokenizer.json: ");
    }
    populate_byte_ids(tok.byte_ids_, by_symbol, b2c, "tokenizer.json: ");
    return tok;
}

Tokenizer Tokenizer::from_gguf(const gguf::File& file) {
    const auto* tokens = file.kv_string_array("tokenizer.ggml.tokens");
    if (tokens == nullptr || tokens->empty()) {
        throw std::invalid_argument("gguf: missing tokenizer.ggml.tokens");
    }
    const std::size_t vocab_size = tokens->size();
    const std::vector<std::int32_t> token_types = read_gguf_token_types(file, vocab_size);

    const auto b2c = byte_to_codepoint();
    const auto byte_decoder = build_byte_decoder(b2c);

    Tokenizer tok;
    tok.token_bytes_.assign(vocab_size, {});
    tok.special_.assign(vocab_size, false);
    tok.added_.assign(vocab_size, false);
    tok.bos_id_ = read_gguf_token_id(file, "tokenizer.ggml.bos_token_id", vocab_size);
    tok.eos_id_ = read_gguf_token_id(file, "tokenizer.ggml.eos_token_id", vocab_size);
    if (const auto pre = file.kv_string("tokenizer.ggml.pre")) {
        tok.pre_tokenizer_ = std::string(*pre);
        if (pre->starts_with("qwen")) {
            tok.split_rule_ = SplitRule::qwen2;
        } else if (*pre == "joyai-llm") {
            tok.split_rule_ = SplitRule::cjk_numeric_v1;
        } else if (*pre == "tekken" || pre->starts_with("tekken-")) {
            tok.split_rule_ = SplitRule::tekken_v15;
        }
    }

    StringIdMap by_symbol;
    by_symbol.reserve(vocab_size);
    tok.vocab_by_bytes_.reserve(vocab_size);

    std::string decoded_bytes;
    for (std::size_t i = 0; i < vocab_size; ++i) {
        const std::string& symbol = (*tokens)[i];
        const auto id = static_cast<std::int32_t>(i);
        const std::int32_t ttype = token_types.empty() ? 0 : token_types[i];
        bool is_added_token = false;
        bool is_special_token = false;
        if (ttype == k_gguf_token_control || ttype == k_gguf_token_unused) {
            is_added_token = true;
            is_special_token = true;
        } else if (ttype == k_gguf_token_user_defined) {
            is_added_token = true;
            is_special_token = false;
        } else if (token_types.empty()) {
            const bool looks_special = symbol.size() >= 5 && symbol.starts_with("<|") && symbol.ends_with("|>");
            if (looks_special || !try_byte_level_to_bytes(symbol, byte_decoder, decoded_bytes)) {
                is_added_token = true;
                is_special_token = true;
            }
        }

        if (is_added_token) {
            if (symbol.empty()) throw std::invalid_argument("gguf: empty added token");
            tok.token_bytes_[i] = symbol;
            tok.special_[i] = is_special_token;
            tok.added_[i] = true;
            tok.added_by_content_.emplace(symbol, id);
            tok.max_added_bytes_ = std::max(tok.max_added_bytes_, symbol.size());
            tok.added_tokens_.push_back(AddedToken{id, symbol, is_special_token});
        } else {
            if (!try_byte_level_to_bytes(symbol, byte_decoder, decoded_bytes)) {
                throw std::invalid_argument("gguf: vocabulary token outside the byte-level alphabet");
            }
            by_symbol.emplace(symbol, id);
            tok.vocab_by_bytes_.emplace(decoded_bytes, id);
            tok.token_bytes_[i] = std::move(decoded_bytes);
            decoded_bytes.clear();
        }
    }
    tok.finalize_added_candidates();

    if (const auto* merges = file.kv_string_array("tokenizer.ggml.merges")) {
        tok.merges_.reset(merges->size());
        std::string merged;
        std::int32_t rank = 0;
        for (const std::string& pair : *merges) {
            const std::string_view sv(pair);
            const std::size_t space = sv.find(' ');
            if (space == std::string_view::npos) throw std::invalid_argument("gguf: malformed merge");
            const std::string_view left = sv.substr(0, space);
            const std::string_view right = sv.substr(space + 1);
            insert_merge_pair(tok.merges_, by_symbol, left, right, merged, rank++, "gguf: ");
        }
    } else {
        tok.merges_.reset(0);
    }

    populate_byte_ids(tok.byte_ids_, by_symbol, b2c, "gguf: ");
    return tok;
}

void Tokenizer::encode_piece(std::string_view piece, std::vector<int32_t>& ids) const {
    if (ignore_merges_ || piece.size() == 1) {
        if (const auto it = vocab_by_bytes_.find(piece); it != vocab_by_bytes_.end()) {
            ids.push_back(it->second);
            return;
        }
    }
    std::vector<BpeNode> nodes(piece.size());
    for (std::size_t i = 0; i < piece.size(); ++i) {
        nodes[i] = BpeNode{.symbol = byte_ids_[static_cast<unsigned char>(piece[i])],
                           .previous = static_cast<std::int32_t>(i) - 1,
                           .next = i + 1 == piece.size() ? -1 : static_cast<std::int32_t>(i + 1)};
    }
    std::priority_queue<BpeCandidate, std::vector<BpeCandidate>, LaterBpeCandidate> queue;
    std::string merged;
    const auto push_candidate = [&](std::int32_t left) {
        if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) return;
        const std::int32_t right = nodes[static_cast<std::size_t>(left)].next;
        if (right < 0) return;
        const std::int32_t ls = nodes[static_cast<std::size_t>(left)].symbol;
        const std::int32_t rs = nodes[static_cast<std::size_t>(right)].symbol;
        std::int32_t rank = -1;
        std::int32_t result = -1;
        if (rank_bpe_) {
            const std::string& lb = token_bytes_[static_cast<std::size_t>(ls)];
            const std::string& rb = token_bytes_[static_cast<std::size_t>(rs)];
            merged.clear();
            merged.reserve(lb.size() + rb.size());
            merged.append(lb);
            merged.append(rb);
            const auto it = vocab_by_bytes_.find(std::string_view(merged));
            if (it == vocab_by_bytes_.end()) return;
            rank = it->second;
            result = it->second;
        } else {
            const auto* rule = merges_.find(pair_key(ls, rs));
            if (rule == nullptr) return;
            rank = rule->rank;
            result = rule->result;
        }
        queue.push(BpeCandidate{rank, left, right, result,
                                nodes[static_cast<std::size_t>(left)].generation,
                                nodes[static_cast<std::size_t>(right)].generation});
    };
    for (std::size_t i = 0; i + 1 < nodes.size(); ++i) push_candidate(static_cast<std::int32_t>(i));
    while (!queue.empty()) {
        const BpeCandidate c = queue.top();
        queue.pop();
        BpeNode& left = nodes[static_cast<std::size_t>(c.left)];
        BpeNode& right = nodes[static_cast<std::size_t>(c.right)];
        if (!left.live || !right.live || left.next != c.right || left.generation != c.left_generation ||
            right.generation != c.right_generation) {
            continue;
        }
        left.symbol = c.result;
        ++left.generation;
        left.next = right.next;
        right.live = false;
        ++right.generation;
        if (left.next >= 0) nodes[static_cast<std::size_t>(left.next)].previous = c.left;
        push_candidate(left.previous);
        push_candidate(c.left);
    }
    for (std::int32_t n = nodes.empty() ? -1 : 0; n >= 0; n = nodes[static_cast<std::size_t>(n)].next) {
        ids.push_back(nodes[static_cast<std::size_t>(n)].symbol);
    }
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>& ids) const {
    if (text.empty()) return;
    if (split_rule_ == SplitRule::tekken_v15 && !uni::is_valid_utf8(text)) {
        std::size_t off = 0;
        while (off < text.size()) {
            std::size_t valid_end = off;
            while (valid_end < text.size()) {
                utf8proc_int32_t cp = 0;
                const utf8proc_ssize_t len = utf8proc_iterate(
                    reinterpret_cast<const utf8proc_uint8_t*>(text.data() + valid_end),
                    static_cast<utf8proc_ssize_t>(text.size() - valid_end), &cp);
                if (len <= 0) break;
                valid_end += static_cast<std::size_t>(len);
            }
            if (valid_end > off) {
                encode_ordinary(text.substr(off, valid_end - off), ids);
                off = valid_end;
            } else {
                ids.push_back(byte_ids_[static_cast<unsigned char>(text[off])]);
                ++off;
            }
        }
        return;
    }
    std::string normalized;
    if (nfc_normalize_) {
        bool has_non_ascii = false;
        for (unsigned char ch : text) {
            if (ch >= 0x80u) {
                has_non_ascii = true;
                break;
            }
        }
        if (has_non_ascii) {
            normalized = uni::normalize_nfc(text);
            text = normalized;
        }
    }
    const auto spans = uni::utf8_codepoints(text, "Tokenizer::encode input");
    std::vector<std::int32_t> cps(spans.size());
    std::vector<std::uint16_t> cls(spans.size());
    for (std::size_t i = 0; i < spans.size(); ++i) {
        cps[i] = spans[i].value;
        cls[i] = classify(spans[i].value);
    }
    const TextView t{cps, cls};
    auto emit_span = [&](std::size_t p_begin, std::size_t p_end) {
        if (p_begin >= p_end) return;
        const std::size_t b = spans[p_begin].offset;
        const std::size_t e = p_end < spans.size() ? spans[p_end].offset : text.size();
        encode_piece(text.substr(b, e - b), ids);
    };
    if (split_rule_ == SplitRule::cjk_numeric_v1) {
        auto run_stage2_3 = [&](std::size_t seg_begin, std::size_t seg_end) {
            std::size_t cur = seg_begin;
            while (cur < seg_end) {
                if (c_cjk_kana(cls[cur])) {
                    std::size_t end = cur + 1;
                    while (end < seg_end && c_cjk_kana(cls[end])) ++end;
                    emit_span(cur, end);
                    cur = end;
                    continue;
                }
                std::size_t gap_end = cur + 1;
                while (gap_end < seg_end && !c_cjk_kana(cls[gap_end])) ++gap_end;
                for (std::size_t p = cur; p < gap_end;) {
                    const std::size_t next = cjk_stage3_end(t, p, gap_end);
                    emit_span(p, next);
                    p = next;
                }
                cur = gap_end;
            }
        };
        std::size_t pos = 0;
        while (pos < cps.size()) {
            if (c_number(cls[pos])) {
                std::size_t end = pos + 1;
                while (end < cps.size() && end - pos < 3 && c_number(cls[end])) ++end;
                emit_span(pos, end);
                pos = end;
                continue;
            }
            std::size_t gap_end = pos + 1;
            while (gap_end < cps.size() && !c_number(cls[gap_end])) ++gap_end;
            run_stage2_3(pos, gap_end);
            pos = gap_end;
        }
        return;
    }
    for (std::size_t pos = 0; pos < cps.size();) {
        const std::size_t end = piece_end(t, pos, split_rule_);
        emit_span(pos, end);
        pos = end;
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool special) const {
    std::vector<int32_t> ids;
    ids.reserve(text.size() / 3 + 1);
    if (!special) {
        encode_ordinary(text, ids);
        return ids;
    }
    encode_special(text, ids, nullptr, 0);
    return ids;
}

void Tokenizer::encode_special(std::string_view text, std::vector<int32_t>& ids, std::vector<TokenBoundary>* boundaries,
                               std::size_t byte_base) const {
    std::size_t ordinary_begin = 0;
    for (std::size_t pos = 0; pos < text.size();) {
        const AddedToken* match = nullptr;
        for (const std::size_t index : added_candidates_[static_cast<unsigned char>(text[pos])]) {
            const AddedToken& token = added_tokens_[index];
            if (text.compare(pos, token.content.size(), token.content) == 0) {
                match = &token;
                break;
            }
        }
        if (match == nullptr) {
            ++pos;
            continue;
        }
        encode_ordinary(text.substr(ordinary_begin, pos - ordinary_begin), ids);
        ids.push_back(match->id);
        pos += match->content.size();
        ordinary_begin = pos;
        if (boundaries != nullptr) boundaries->push_back(TokenBoundary{byte_base + pos, ids.size()});
    }
    encode_ordinary(text.substr(ordinary_begin), ids);
}

std::string Tokenizer::decode(std::span<const int32_t> ids) const {
    std::string out;
    for (const int32_t id : ids) {
        if (id >= 0 && static_cast<std::size_t>(id) < token_bytes_.size()) {
            out += token_bytes_[static_cast<std::size_t>(id)];
        }
    }
    return out;
}

std::string Tokenizer::decode_lossy(std::span<const int32_t> ids) const { return uni::utf8_lossy(decode(ids)); }

std::string Tokenizer::token_bytes(int32_t id) const { return std::string(token_bytes_view(id)); }

std::string_view Tokenizer::token_bytes_view(int32_t id) const noexcept {
    if (id < 0 || static_cast<std::size_t>(id) >= token_bytes_.size()) return {};
    return token_bytes_[static_cast<std::size_t>(id)];
}

std::optional<int32_t> Tokenizer::token_id(std::string_view added_token) const {
    const auto it = added_by_content_.find(added_token);
    if (it == added_by_content_.end()) return std::nullopt;
    return it->second;
}

}
