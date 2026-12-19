#include "cli/sampling_defaults.h"

#include "core/checkpoint.h"
#include "core/gguf.h"
#include "core/log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>

namespace seppia::cli::sampling {
namespace {

constexpr double k_max_repeat_penalty = 1e9;

bool in_range(double v, double lo, double hi, bool open_lo) noexcept {
    return (open_lo ? v > lo : v >= lo) && v <= hi;
}

int clamp_int(int64_t v) noexcept {
    return static_cast<int>(std::clamp<int64_t>(v, std::numeric_limits<int>::min(),
                                                std::numeric_limits<int>::max()));
}

bool read_gguf_kv(const gguf::File& file, Sampling& s) {
    bool found = false;
    const auto read_f = [&](std::string_view key, double lo, double hi, float& dst, bool open_lo = false) {
        const std::optional<double> v = file.kv_f64(key);
        if (!v) return;
        found = true;
        if (in_range(*v, lo, hi, open_lo)) dst = static_cast<float>(*v);
    };
    read_f("general.sampling.temp", 0.0, 2.0, s.temperature);
    read_f("general.sampling.top_p", 0.0, 1.0, s.top_p, true);
    read_f("general.sampling.min_p", 0.0, 1.0, s.min_p);
    if (const auto k = file.kv_i64("general.sampling.top_k")) {
        found = true;
        s.top_k = *k > 0 ? std::optional<int>(clamp_int(*k)) : std::nullopt;
    }
    const std::optional<int64_t> last_n = file.kv_i64("general.sampling.penalty_last_n");
    if (last_n) found = true;
    if (last_n && *last_n == 0) return found;
    read_f("general.sampling.penalty_repeat", 0.0, k_max_repeat_penalty, s.repeat_penalty, true);
    if (last_n && *last_n >= -1) s.repeat_last_n = clamp_int(*last_n);
    return found;
}

bool read_generation_config(std::string_view raw_json, Sampling& s) {
    try {
        const auto cfg = nlohmann::json::parse(raw_json);
        const auto read_f = [&](const char* key, double lo, double hi, float& dst, bool open_lo = false) {
            const auto it = cfg.find(key);
            if (it == cfg.end() || !it->is_number()) return;
            const double v = it->get<double>();
            if (in_range(v, lo, hi, open_lo)) dst = static_cast<float>(v);
        };
        read_f("temperature", 0.0, 2.0, s.temperature);
        read_f("top_p", 0.0, 1.0, s.top_p, true);
        if (const auto it = cfg.find("top_k"); it != cfg.end() && it->is_number_integer()) {
            const int64_t k = it->get<int64_t>();
            s.top_k = k > 0 ? std::optional<int>(clamp_int(k)) : std::nullopt;
        }
        read_f("min_p", 0.0, 1.0, s.min_p);
        read_f("presence_penalty", -2.0, 2.0, s.presence_penalty);
        read_f("frequency_penalty", -2.0, 2.0, s.frequency_penalty);
        read_f("repetition_penalty", 0.0, k_max_repeat_penalty, s.repeat_penalty, true);
        read_f("repeat_penalty", 0.0, k_max_repeat_penalty, s.repeat_penalty, true);
    } catch (const nlohmann::json::exception&) {
        return false;
    }
    return true;
}

}  // namespace

Defaults load(const std::filesystem::path& model_path) {
    Defaults d;
    std::filesystem::path resolved;
    try {
        resolved = checkpoint::resolve_model_path(model_path);
    } catch (...) {
        return d;
    }
    try {
        if (auto pg = checkpoint::open_primary_gguf(resolved)) {
            if (read_gguf_kv(*pg, d.values)) d.origin = Origin::gguf;
            return d;
        }
    } catch (const std::runtime_error& e) {
        log::warn(std::string("cannot read GGUF sampling defaults: ") + e.what());
        return d;
    }
    try {
        if (const auto gen_cfg = checkpoint::read_optional_meta_text(resolved, "generation_config.json")) {
            if (read_generation_config(*gen_cfg, d.values)) d.origin = Origin::generation_config;
        }
    } catch (...) {
    }
    return d;
}

std::string_view label(Origin origin) noexcept {
    switch (origin) {
        case Origin::gguf: return "gguf general.sampling";
        case Origin::generation_config: return "generation_config.json";
        case Origin::builtin: break;
    }
    return "built-in";
}

std::string describe(const Sampling& s) {
    char buf[256];
    const std::string top_k = s.top_k ? std::to_string(*s.top_k) : std::string("off");
    std::snprintf(buf, sizeof(buf),
                  "temperature=%.2f top_p=%.2f top_k=%s min_p=%.2f presence_penalty=%.2f "
                  "frequency_penalty=%.2f repeat_penalty=%.2f repeat_last_n=%d",
                  static_cast<double>(s.temperature), static_cast<double>(s.top_p), top_k.c_str(),
                  static_cast<double>(s.min_p), static_cast<double>(s.presence_penalty),
                  static_cast<double>(s.frequency_penalty), static_cast<double>(s.repeat_penalty),
                  s.repeat_last_n);
    std::string out(buf);
    if (s.thinking_temperature >= 0.0f && s.answer_temperature >= 0.0f) {
        char extra[96];
        std::snprintf(extra, sizeof(extra), " thinking_temperature=%.2f answer_temperature=%.2f",
                      static_cast<double>(s.thinking_temperature),
                      static_cast<double>(s.answer_temperature));
        out += extra;
    }
    return out;
}

}
