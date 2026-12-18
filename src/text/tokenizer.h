#pragma once

#include "core/math.h"
#include "core/string_map.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::gguf {
class File;
}

namespace seppia::text {

using StringIdMap = seppia::StringMap<int32_t>;

struct AddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
};

class BpeMergeTable {
  public:
    struct Entry {
        std::uint64_t key = 0;
        int32_t rank = 0;
        int32_t result = -1;
    };

    void reset(std::size_t rule_count);
    bool insert(std::uint64_t key, int32_t rank, int32_t result);

    const Entry* find(std::uint64_t key) const noexcept {
        std::uint64_t index = math::splitmix64(key) & mask_;
        while (true) {
            const Entry& entry = slots_[index];
            if (entry.result < 0) return nullptr;
            if (entry.key == key) return &entry;
            index = (index + 1U) & mask_;
        }
    }

  private:
    std::vector<Entry> slots_ = std::vector<Entry>(1);
    std::uint64_t mask_ = 0;
};

struct TokenBoundary {
    std::size_t byte = 0;
    std::size_t tokens = 0;
};

class Tokenizer {
  public:
    enum class SplitRule : uint8_t { gpt4_o200k, qwen2, cjk_numeric_v1, tekken_v15 };
    static Tokenizer load(const std::filesystem::path& model_path);
    static Tokenizer from_json(std::string_view tokenizer_json);
    static Tokenizer from_tekken(std::string_view tekken_json);
    static Tokenizer from_tiktoken(std::string_view tiktoken_model,
                                   std::string_view tokenizer_config_json = {});
    static Tokenizer from_gguf(const gguf::File& file);

    std::vector<int32_t> encode(std::string_view text, bool special) const;
    void encode_special(std::string_view text, std::vector<int32_t>& ids, std::vector<TokenBoundary>* boundaries,
                        std::size_t byte_base) const;
    std::size_t max_added_token_bytes() const noexcept { return max_added_bytes_; }
    std::string decode(std::span<const int32_t> ids) const;
    std::string decode_lossy(std::span<const int32_t> ids) const;
    std::string token_bytes(int32_t id) const;
    std::string_view token_bytes_view(int32_t id) const noexcept;
    std::optional<int32_t> token_id(std::string_view added_token) const;

    std::optional<int32_t> bos_token_id() const noexcept { return bos_id_; }
    std::optional<int32_t> eos_token_id() const noexcept { return eos_id_; }
    std::string_view pre_tokenizer() const noexcept { return pre_tokenizer_; }
    SplitRule split_rule() const noexcept { return split_rule_; }

    bool is_special(int32_t id) const noexcept {
        return id >= 0 && static_cast<std::size_t>(id) < special_.size() && special_[static_cast<std::size_t>(id)];
    }
    bool is_added(int32_t id) const noexcept {
        return id >= 0 && static_cast<std::size_t>(id) < added_.size() && added_[static_cast<std::size_t>(id)];
    }
    const std::vector<AddedToken>& added_tokens() const noexcept { return added_tokens_; }
    std::size_t vocab_size() const noexcept { return token_bytes_.size(); }

  private:
    Tokenizer() = default;
    void finalize_added_candidates();
    void encode_ordinary(std::string_view text, std::vector<int32_t>& ids) const;
    void encode_piece(std::string_view piece, std::vector<int32_t>& ids) const;

    std::vector<std::string> token_bytes_;
    std::vector<bool> special_;
    std::vector<bool> added_;
    StringIdMap vocab_by_bytes_;
    BpeMergeTable merges_;
    std::array<int32_t, 256> byte_ids_{};
    std::size_t max_added_bytes_ = 0;
    std::vector<AddedToken> added_tokens_;
    std::array<std::vector<std::size_t>, 256> added_candidates_;
    StringIdMap added_by_content_;
    std::optional<int32_t> bos_id_;
    std::optional<int32_t> eos_id_;
    SplitRule split_rule_ = SplitRule::gpt4_o200k;
    std::string pre_tokenizer_;
    bool rank_bpe_ = false;
    bool nfc_normalize_ = false;
    bool ignore_merges_ = true;
};

}
