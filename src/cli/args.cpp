#include "cli/args.h"

#include "core/os.h"
#include "core/parse.h"
#include "engine/options.h"
#include "models/common/qcache.h"
#include "text/grammar.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <utility>

namespace seppia::cli {
namespace {

std::string upper_metavar(std::string_view name) {
    if (name.starts_with("--")) name.remove_prefix(2);
    std::string out = parse::ascii_upper(name);
    std::replace(out.begin(), out.end(), '-', '_');
    return out;
}

template <class Enum, std::size_t N>
std::vector<std::string> enum_choices(const std::array<std::pair<std::string_view, Enum>, N>& table) {
    std::vector<std::string> out;
    out.reserve(N);
    for (const auto& [name, val] : table) {
        (void)val;
        out.emplace_back(name);
    }
    return out;
}

template <class Enum, std::size_t N>
std::string join_names(const std::array<std::pair<std::string_view, Enum>, N>& table) {
    std::string out;
    for (std::size_t i = 0; i < N; ++i) {
        if (i > 0) out += ',';
        out += table[i].first;
    }
    return out;
}

std::string format_help_row(const std::string& left, const std::string& help) {
    std::string out = "  " + left;
    if (out.size() <= 22) out.resize(24, ' ');
    else out += "\n" + std::string(24, ' ');
    out += help;
    out += '\n';
    return out;
}

std::size_t edit_distance(std::string_view a, std::string_view b) {
    std::vector<std::size_t> row(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j) row[j] = j;
    for (std::size_t i = 1; i <= a.size(); ++i) {
        std::size_t diag = row[0];
        row[0] = i;
        for (std::size_t j = 1; j <= b.size(); ++j) {
            const std::size_t up = row[j];
            row[j] = std::min({row[j] + 1, row[j - 1] + 1, diag + (a[i - 1] == b[j - 1] ? 0u : 1u)});
            diag = up;
        }
    }
    return row[b.size()];
}

bool is_option_token(std::string_view token) noexcept {
    if (token.size() < 2 || token[0] != '-') return false;
    const unsigned char next = static_cast<unsigned char>(token[1]);
    return !std::isdigit(next) && next != '.';
}

constexpr std::array<std::pair<std::string_view, weights::DenseFormat>, 3> k_drafter_quant_names{{
    {"int4", weights::DenseFormat::int4},
    {"int8", weights::DenseFormat::int8},
    {"bf16", weights::DenseFormat::bf16},
}};

bool one_of(std::string_view value, std::initializer_list<std::string_view> names) {
    const std::string lower = parse::ascii_lower(value);
    return std::find(names.begin(), names.end(), lower) != names.end();
}

bool is_tri_toggle_token(std::string_view value) {
    return one_of(value, {"auto", "on", "off", "1", "0", "true", "false"});
}

std::optional<bool> parse_tri_toggle(std::string_view key, std::string_view value) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(value));
    if (lower == "auto") return std::nullopt;
    if (lower == "on" || lower == "1" || lower == "true") return true;
    if (lower == "off" || lower == "0" || lower == "false") return false;
    parse::fail(key, value, "expected auto, on, off, 1, 0, true, or false");
}

void require_unit_suffix(std::string_view key, std::string_view spec, bool allow_off,
                         bool allow_auto = false) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(spec));
    if (lower.empty()) parse::fail(key, spec, "empty size");
    if (allow_auto && lower == "auto") return;
    if (allow_off && (lower == "off" || lower == "none" || lower == "0")) return;
    if (!std::isalpha(static_cast<unsigned char>(lower.back()))) {
        parse::fail(key, spec, "explicit unit suffix required (e.g. 512M, 4G, 16GiB)");
    }
}

void check_range(double v, double lo, double hi, const char* msg) {
    if (!(v >= lo && v <= hi)) throw std::invalid_argument(msg);
}

void check_nonneg(double v, const char* msg) {
    if (!(v >= 0.0 && std::isfinite(v))) throw std::invalid_argument(msg);
}

}

ArgParser::ArgParser(std::string prog, std::string description)
    : prog_(std::move(prog)), description_(std::move(description)) {}

void ArgParser::positional(std::string metavar, std::string help, std::string* out, bool required) {
    positionals_.push_back(Positional{std::move(metavar), std::move(help), out, required, false});
}

void ArgParser::section(std::string heading) {
    sections_.emplace_back(args_.size(), std::move(heading));
}

void ArgParser::add_option(std::string name, std::string metavar, std::string help, Target target,
                           std::vector<std::string> choices, bool required) {
    if (!std::holds_alternative<bool*>(target) && metavar.empty()) metavar = upper_metavar(name);
    Arg arg;
    arg.name = std::move(name);
    arg.metavar = std::move(metavar);
    arg.help = std::move(help);
    arg.target = target;
    arg.choices = std::move(choices);
    arg.required = required;
    args_.push_back(std::move(arg));
}

void ArgParser::flag(std::string name, std::string help, bool* out) {
    add_option(std::move(name), {}, std::move(help), out, {}, false);
}

void ArgParser::advanced_flag(std::string name, std::string help, bool* out) {
    flag(std::move(name), std::move(help), out);
    args_.back().advanced = true;
}

void ArgParser::option(std::string name, std::string metavar, std::string help, std::string* out,
                       std::vector<std::string> choices, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, std::move(choices), required);
}

void ArgParser::option(std::string name, std::string metavar, std::string help,
                       std::vector<std::string>* out, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, {}, required);
}

void ArgParser::option(std::string name, std::string metavar, std::string help, int* out, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, {}, required);
}

void ArgParser::option(std::string name, std::string metavar, std::string help, double* out, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, {}, required);
}

void ArgParser::toggle(std::string name, std::string metavar, std::string help, std::string* out,
                       std::string bare, Accepts accepts) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, {}, false);
    args_.back().bare = std::move(bare);
    args_.back().accepts = std::move(accepts);
}

void ArgParser::alias(std::string alias, std::string name, std::optional<std::string> value) {
    aliases_.push_back(Alias{std::move(alias), std::move(name), std::move(value)});
}

void ArgParser::exclusive(std::vector<std::string> names) {
    groups_.push_back(Group{std::move(names)});
}

const ArgParser::Arg* ArgParser::lookup(std::string_view name) const noexcept {
    for (const Arg& a : args_) {
        if (a.name == name) return &a;
    }
    if (const Alias* al = find_alias(name)) {
        for (const Arg& a : args_) {
            if (a.name == al->canonical) return &a;
        }
    }
    return nullptr;
}

ArgParser::Arg* ArgParser::find(std::string_view name) noexcept {
    for (Arg& a : args_) {
        if (a.name == name) return &a;
    }
    return nullptr;
}

const ArgParser::Alias* ArgParser::find_alias(std::string_view name) const noexcept {
    for (const Alias& a : aliases_) {
        if (a.name == name) return &a;
    }
    return nullptr;
}

std::string ArgParser::suggest(std::string_view token) const {
    std::string best;
    std::size_t best_dist = std::max<std::size_t>(2, token.size() / 3) + 1;
    auto consider = [&](const std::string& name, bool visible) {
        if (!visible) return;
        const std::size_t d = edit_distance(token, name);
        if (d < best_dist) {
            best_dist = d;
            best = name;
        }
    };
    for (const Arg& a : args_) {
        if (a.name.starts_with(token) && token.size() > 2) return a.name;
    }
    for (const Arg& a : args_) consider(a.name, true);
    for (const Alias& a : aliases_) consider(a.name, a.name.starts_with("--"));
    for (const std::string_view builtin : {"--help", "--help-all"}) consider(std::string(builtin), true);
    return best;
}

void ArgParser::store(Arg& arg, const std::string& value) {
    std::visit(
        [&](auto* ptr) {
            using Ptr = std::decay_t<decltype(ptr)>;
            if constexpr (std::is_same_v<Ptr, bool*>) {
                if (ptr) *ptr = true;
            } else if constexpr (std::is_same_v<Ptr, std::string*>) {
                if (!arg.choices.empty() &&
                    std::find(arg.choices.begin(), arg.choices.end(), value) == arg.choices.end()) {
                    std::string list;
                    for (const std::string& c : arg.choices) {
                        if (!list.empty()) list += ", ";
                        list += '\'';
                        list += c;
                        list += '\'';
                    }
                    throw ArgError("argument " + arg.name + ": invalid choice '" + value +
                                   "' (choose from " + list + ")");
                }
                *ptr = value;
            } else if constexpr (std::is_same_v<Ptr, std::vector<std::string>*>) {
                ptr->push_back(value);
            } else if constexpr (std::is_same_v<Ptr, int*> || std::is_same_v<Ptr, double*>) {
                using T = std::remove_pointer_t<Ptr>;
                try {
                    *ptr = parse::number<T>(arg.name, value, value);
                } catch (const std::invalid_argument&) {
                    const char* kind = std::is_same_v<T, int> ? "int" : "float";
                    throw ArgError("argument " + arg.name + ": invalid " + kind + " value '" + value + "'");
                }
            }
        },
        arg.target);
}

void ArgParser::check_groups(const Arg& arg) const {
    for (const Group& g : groups_) {
        if (std::find(g.names.begin(), g.names.end(), arg.name) == g.names.end()) continue;
        for (const std::string& other : g.names) {
            const Arg* o = lookup(other);
            if (other != arg.name && o && o->given) {
                throw ArgError("argument " + arg.name + ": not allowed with argument " + other);
            }
        }
    }
}

void ArgParser::parse_or_throw(int argc, char** argv) {
    std::vector<std::string> unrecognized;
    std::size_t next_pos = 0;
    bool only_positionals = false;

    for (int i = 1; i < argc; ++i) {
        std::string token = argv[i];
        if (!only_positionals && (token == "-h" || token == "--help")) throw HelpRequested{};
        if (!only_positionals && token == "--help-all") {
            HelpRequested all;
            all.all = true;
            throw all;
        }
        if (!only_positionals && token == "--") {
            only_positionals = true;
            continue;
        }
        if (only_positionals || !is_option_token(token)) {
            if (next_pos < positionals_.size()) {
                *positionals_[next_pos].out = token;
                positionals_[next_pos].given = true;
                ++next_pos;
            } else {
                unrecognized.push_back(token);
            }
            continue;
        }

        std::optional<std::string> inline_value;
        if (const std::size_t eq = token.find('='); token.starts_with("--") && eq != std::string::npos) {
            inline_value = token.substr(eq + 1);
            token.resize(eq);
        }
        Arg* arg = find(token);
        std::optional<std::string> forced;
        bool aliased = false;
        if (!arg) {
            if (const Alias* al = find_alias(token)) {
                arg = find(al->canonical);
                forced = al->value;
                aliased = true;
            }
        }
        if (!arg && token.starts_with("--") && token.find('_') != std::string::npos) {
            std::string normalized = token;
            std::replace(normalized.begin() + 2, normalized.end(), '_', '-');
            arg = find(normalized);
            if (!arg) {
                if (const Alias* al = find_alias(normalized)) {
                    arg = find(al->canonical);
                    forced = al->value;
                    aliased = true;
                }
            }
        }
        if (!arg) {
            unrecognized.push_back(argv[i]);
            continue;
        }
        if (forced.has_value()) {
            if (inline_value.has_value()) {
                throw ArgError("argument " + token + ": ignored explicit argument '" + *inline_value + "'");
            }
            store(*arg, *forced);
        } else if (is_flag(*arg)) {
            if (inline_value.has_value()) {
                throw ArgError("argument " + arg->name + ": ignored explicit argument '" + *inline_value + "'");
            }
            if (bool* p = std::get<bool*>(arg->target)) *p = true;
        } else if (inline_value.has_value()) {
            store(*arg, *inline_value);
        } else if (arg->bare.has_value() && !aliased) {
            if (i + 1 < argc && arg->accepts && arg->accepts(argv[i + 1])) {
                store(*arg, argv[++i]);
            } else {
                store(*arg, *arg->bare);
            }
        } else {
            const bool missing_val = i + 1 >= argc || is_option_token(argv[i + 1]);
            if (missing_val) throw ArgError("argument " + token + ": expected one argument");
            store(*arg, argv[++i]);
        }
        check_groups(*arg);
        arg->given = true;
    }
    finish(unrecognized);
}

void ArgParser::finish(const std::vector<std::string>& unrecognized) const {
    for (const Positional& p : positionals_) {
        if (p.required && !p.given) {
            throw ArgError("missing required positional argument: " + p.metavar);
        }
    }
    std::string missing;
    for (const Arg& a : args_) {
        if (a.required && !a.given) {
            if (!missing.empty()) missing += ", ";
            missing += a.name;
        }
    }
    if (!missing.empty()) throw ArgError("the following arguments are required: " + missing);

    if (unrecognized.empty()) return;
    std::string list;
    std::string hint;
    for (const std::string& u : unrecognized) {
        if (!list.empty()) list += ' ';
        list += u;
        if (hint.empty() && is_option_token(u)) {
            const std::string name = u.substr(0, u.find('='));
            const std::string guess = suggest(name);
            if (!guess.empty()) hint = " (did you mean " + guess + "?)";
        }
    }
    throw ArgError("unrecognized arguments: " + list + hint);
}

void ArgParser::parse(int argc, char** argv) {
    try {
        parse_or_throw(argc, argv);
    } catch (const HelpRequested& h) {
        std::cout << help(h.all);
        std::exit(0);
    } catch (const ArgError& e) {
        std::cerr << usage() << prog_ << ": error: " << e.what() << "\n";
        std::exit(2);
    }
}

bool ArgParser::given(std::string_view name) const noexcept {
    const Arg* a = lookup(name);
    return a != nullptr && a->given;
}

std::string ArgParser::usage() const {
    std::string out = "usage: " + prog_;
    for (const Positional& p : positionals_) {
        out += p.required ? (" " + p.metavar) : (" [" + p.metavar + "]");
    }
    if (!args_.empty()) out += " [options]";
    out += '\n';
    return out;
}

std::string ArgParser::help(bool all) const {
    std::string out = usage() + "\n" + description_ + "\n";
    if (!positionals_.empty()) {
        out += "\npositional arguments:\n";
        for (const Positional& p : positionals_) {
            out += format_help_row(p.metavar, p.help);
        }
    }
    out += "\noptions:\n";
    out += format_help_row("-h, --help", "show common options and exit");
    out += format_help_row("--help-all", "show every option, including advanced ones");

    std::size_t hidden = 0;
    std::size_t next_sec = 0;
    std::string pending_heading;
    for (std::size_t i = 0; i < args_.size(); ++i) {
        while (next_sec < sections_.size() && sections_[next_sec].first == i) {
            pending_heading = sections_[next_sec].second;
            ++next_sec;
        }
        const Arg& a = args_[i];
        if (a.advanced && !all) {
            ++hidden;
            continue;
        }
        if (!pending_heading.empty()) {
            out += "\n" + pending_heading + ":\n";
            pending_heading.clear();
        }
        std::string left;
        for (const Alias& al : aliases_) {
            if (al.canonical == a.name && !al.value.has_value() && !al.name.starts_with("--")) {
                if (!left.empty()) left += ", ";
                left += al.name;
            }
        }
        if (!left.empty()) left += ", ";
        left += is_flag(a) ? a.name
                           : a.bare.has_value() ? a.name + " [" + a.metavar + "]"
                                                : a.name + " " + a.metavar;
        for (const Alias& al : aliases_) {
            if (al.canonical == a.name && al.value.has_value()) {
                left += ", ";
                left += al.name;
            }
        }
        out += format_help_row(left, a.help);
    }
    if (hidden > 0) {
        out += "\n" + std::to_string(hidden) + " advanced options hidden; run '" + prog_ +
               " --help-all' to list them.\n";
    }
    return out;
}

bool is_toggle_token(std::string_view value) {
    return one_of(value, {"on", "off", "1", "0", "true", "false"});
}

bool parse_toggle_bool(std::string_view key, std::string_view value) {
    const std::string lower = parse::ascii_lower(parse::trim_ascii(value));
    if (lower == "on" || lower == "1" || lower == "true") return true;
    if (lower == "off" || lower == "0" || lower == "false") return false;
    parse::fail(key, value, "expected on, off, 1, 0, true, or false");
}

std::filesystem::path default_kv_disk_dir() {
    if (const std::string env_dir = env::str("SEPPIA_KV_DISK_DIR"); !env_dir.empty()) {
        const std::string lo = parse::ascii_lower(env_dir);
        if (lo != "off" && lo != "auto") return env_dir;
    }
    return os::home_dir() / ".cache" / "seppia" / "kv";
}

void add_engine_flags(ArgParser& ap, EngineFlags& f) {
    ap.positional("MODEL", "model checkpoint directory (Safetensors) or .gguf file", &f.model, false);
    ap.section("engine options");
    ap.option("--quant", "COMP=FMT[,...]",
              "quantization spec (repeatable):\n"
              "                        dense={auto,native,bf16,fp8,mxfp8,int8,int4}\n"
              "                        exl3-dense={" + join_names(weights::k_exl3_dense_names) + "}\n"
              "                        drafter={int4,int8,bf16}\n"
              "                        kv={" + join_names(kv::k_format_names) + "}\n"
              "                        vision={" + join_names(gpu::k_vision_format_names) + "}",
              &f.quant);
    ap.option("--ctx", "N|auto", "maximum context tokens or 'auto'", &f.ctx);
    std::vector<std::string> drafters = enum_choices(draft::k_kind_names);
    drafters.insert(drafters.begin(), "auto");
    ap.option("--drafter", "{auto," + join_names(draft::k_kind_names) + "}",
              "speculative drafter (auto: profile default + DFlash2 discovery)", &f.drafter,
              std::move(drafters));
    ap.flag("--spec", "shorthand for --drafter dspark", &f.spec);
    ap.exclusive({"--drafter", "--spec"});
    ap.option("--drafter-path", "PATH", "drafter weights (default: <MODEL>/dflash2 or <MODEL>-DFlash2)",
              &f.drafter_path);
    ap.option("--suffix-corpus", "PATH", "Tier-2 suffix corpus from 'seppia suffix-build' (.bin)",
              &f.suffix_corpus);
    ap.toggle("--vision", "auto|on|off|resident|dynamic",
              "vision tower mode (use --vision-path or --vision=PATH for explicit weights)",
              &f.vision, "on", [](std::string_view v) {
                  return one_of(v, {"auto", "on", "off", "resident", "dynamic", "1", "0", "true", "false"});
              });
    ap.alias("--no-vision", "--vision", "off");
    ap.option("--vision-path", "PATH", "explicit mmproj-*.gguf or Safetensors vision encoder path",
              &f.vision_path);
    ap.alias("--mmproj", "--vision-path");
    ap.toggle("--embed-host", "auto|on|off", "BF16 embedding table in pinned host RAM (bare: on)",
              &f.embed_host, "on", is_tri_toggle_token);
    ap.alias("--no-embed-host", "--embed-host", "off");
    ap.toggle("--kv-grow", "on|off", "grow KV cache on demand via CUDA VMM (default: on, bare: on)",
              &f.kv_grow, "on", is_toggle_token);
    ap.alias("--no-kv-grow", "--kv-grow", "off");
    ap.option("--kv-host-budget", "SIZE|auto|off", "pinned host-RAM KV parking budget", &f.kv_host_budget);
    ap.option("--vram-budget", "SIZE|auto",
              "VRAM cap, e.g. 8gb, 12gb, 16gb (auto: free VRAM); MoE experts spill to pinned host RAM",
              &f.vram_budget);
    ap.flag("--gpu-plan", "print dry-run GPU/RAM memory plan and exit without loading weights",
            &f.gpu_plan);
    ap.option("--kv-disk", "off|auto|DIR",
              "NVMe KV parking (auto: $SEPPIA_KV_DISK_DIR or ~/.cache/seppia/kv)", &f.kv_disk);
    ap.alias("--kv-disk-dir", "--kv-disk");
    ap.option("--kv-disk-budget", "SIZE", "NVMe KV parking budget (default: 16gb with --kv-disk)",
              &f.kv_disk_budget);
    ap.option("--device", "N", "CUDA device index (default: 0)", &f.device);

    ap.section("advanced engine options");
    ap.advanced_option("--profile", "{" + join_names(gpu::k_preset_names) + "}",
                       "GPU serving profile (default: auto)", &f.profile,
                       enum_choices(gpu::k_preset_names));
    ap.advanced_option("--prefill-chunk", "N", "prompt tokens per prefill chunk", &f.prefill_chunk);
    ap.advanced_option("--moe-host-budget", "SIZE|auto|off",
                       "MoE expert bytes kept in pinned host RAM (unit required; auto fits --vram-budget)",
                       &f.moe_host_budget);
    ap.advanced_option("--moe-host-mb", "MiB|SIZE|auto|off",
                       "legacy MiB alias for --moe-host-budget (bare integer = MiB)",
                       &f.moe_host_mb);
    ap.exclusive({"--moe-host-budget", "--moe-host-mb"});
    ap.advanced_option("--spill-mode", "{" + join_names(k_spill_mode_names) + "}",
                       "spilled-MoE execution mode: auto, hybrid (CPU miss + GPU LRU), or gpu",
                       &f.spill_mode, enum_choices(k_spill_mode_names));
    ap.advanced_toggle("--lm-head-q6", "on|off",
                       "quantize lm_head to Q6_K at load time to reclaim VRAM for MoE experts (default: off)",
                       &f.lm_head_q6, "on", is_toggle_token);
    ap.alias("--no-lm-head-q6", "--lm-head-q6", "off");
    ap.advanced_option("--vram-reserve", "SIZE|off",
                       "explicit VRAM safety floor override (unit required, e.g. 512M, 1G)",
                       &f.vram_reserve);
    ap.advanced_option("--vram-reserve-mib", "N|SIZE",
                       "legacy MiB alias for --vram-reserve (bare integer = MiB)",
                       &f.vram_reserve_mib);
    ap.exclusive({"--vram-reserve", "--vram-reserve-mib"});
    ap.advanced_option("--peer-gpus", "LIST",
                       "comma-separated peer GPU indices for Tier-1 expert offload (e.g. 1,2)",
                       &f.peer_gpus);
    ap.advanced_option("--plan-reclaim", "CARD:SIZE",
                       "expected reclaimable VRAM per GPU for dry-run planning (unit required, repeatable)",
                       &f.plan_reclaim);
    ap.advanced_option("--plan-reclaim-mib", "CARD:MIB",
                       "legacy MiB alias for --plan-reclaim (repeatable)",
                       &f.plan_reclaim_mib);
    ap.exclusive({"--plan-reclaim", "--plan-reclaim-mib"});
    ap.advanced_option("--min-confidence", "F",
                       "minimum draft token probability threshold [0, 1] (0 disables adaptive cutoff)",
                       &f.min_confidence);
    ap.alias("--drafter-min-confidence", "--min-confidence");
    ap.advanced_option("--draft-tokens", "N",
                       "maximum speculative draft tokens per round [1, 16] "
                       "(clamped per drafter: <=7 for dspark/mtp/suffix, <=block_size-1 for dflash2)",
                       &f.draft_tokens);
    ap.alias("--drafter-tokens", "--draft-tokens");
    ap.advanced_option("--draft-shortlist", "PATH", "custom uint32 draft shortlist binary for DSpark",
                       &f.draft_shortlist);
    ap.alias("--drafter-shortlist", "--draft-shortlist");
    ap.advanced_option("--draft-experts", "N",
                       "active expert subset for native drafter (0 keeps all)", &f.draft_experts);
    ap.alias("--drafter-experts", "--draft-experts");
    ap.advanced_option("--draft-profile", "PATH",
                       "expert ID profile list for --draft-experts pruning", &f.draft_profile);
    ap.alias("--drafter-profile", "--draft-profile");
    ap.advanced_toggle("--prompt-skip", "on|off",
                       "prefill tail-only prompt skip optimization (default: on)",
                       &f.prompt_skip, "on", is_toggle_token);
    ap.alias("--no-prompt-skip", "--prompt-skip", "off");
    ap.advanced_option("--ple-path", "PATH", "external PLE n-gram table checkpoint", &f.ple_path);
    ap.advanced_option("--ple-io", "{" + join_names(k_ple_io_names) + "}",
                       "PLE n-gram table I/O mode (default: auto)", &f.ple_io,
                       enum_choices(k_ple_io_names));
    ap.advanced_option("--ple-cache", "auto|off|SIZE",
                       "bounded host-RAM cache for direct-streamed PLE table (e.g. 512mb, 1gb)",
                       &f.ple_cache);
    ap.advanced_option("--lora", "PATH[:SCALE]",
                       "GGUF or Safetensors/PEFT LoRA adapter folded into dense weights at load "
                       "(repeatable, default scale 1.0)",
                       &f.lora);
    ap.advanced_option("--extra-weights", "PATH",
                       "additional weight overlay file/directory (GGUF, Safetensors, or Pack v3; repeatable)",
                       &f.extra_weights);
    ap.advanced_flag("--verify-pack",
                     "verify SHA-256 checksums of all mounted Pack v3 archives before loading",
                     &f.verify_pack);
    ap.advanced_option("--layer-policy", "SPEC", "per-layer dense weight policy override", &f.layer_policy);
    ap.advanced_option("--quant-override-dir", "DIR", "directory with GPTQ INT4 safetensors overrides",
                       &f.quant_override_dir);
    ap.advanced_option("--ablate", "PATH", "ablation safetensors path", &f.ablate);
    ap.advanced_option("--steer", "PATH", "steering vector path (.safetensors or .gguf)", &f.steer);
    ap.advanced_option("--steer-scale", "F", "multiplier for steering alphas (default: 1.0)", &f.steer_scale);
    ap.advanced_option("--control-vector", "PATH[:SCALE][,...]",
                       "GGUF control vector(s) to add per layer (repeatable, default scale 1.0)",
                       &f.control_vector);
    ap.alias("--control-vector-scaled", "--control-vector");
    ap.advanced_option("--control-vector-layer-range", "START:END",
                       "inclusive layer range for control vectors (default: 1:n_layer-1)",
                       &f.control_layer_range);
    ap.advanced_option("--min-park-tokens", "N", "minimum prompt length for KV parking (default: 256)",
                       &f.min_park_tokens);
    ap.option("--max-batch", "auto|N", "maximum concurrent batch slots (default: auto)", &f.max_batch);
    ap.option("--cache-isolation", "{global,tenant,off}", "KV prefix cache isolation mode (default: global)",
              &f.cache_isolation, {"global", "tenant", "off"});
    ap.advanced_option("--itl-target-ms", "N", "target inter-token latency in ms for chunked prefill (0 = off)",
                       &f.itl_target_ms);
    ap.advanced_toggle("--multi-slot-spec", "on|off",
                       "multi-slot speculative decoding (default: on)", &f.multi_slot_spec, "on",
                       is_toggle_token);
    ap.alias("--no-multi-slot-spec", "--multi-slot-spec", "off");
    ap.advanced_option("--qcache-dir", "DIR", "on-disk quantized dense weight cache directory", &f.qcache_dir);
    ap.advanced_toggle("--qcache", "on|off", "on-disk quantized dense weight cache (default: on)",
                       &f.qcache, "on", is_toggle_token);
    ap.alias("--no-qcache", "--qcache", "off");
    ap.advanced_toggle("--cuda-graphs", "on|off", "CUDA graph capture and replay (default: on)",
                       &f.cuda_graphs, "on", is_toggle_token);
    ap.alias("--no-cuda-graphs", "--cuda-graphs", "off");
    ap.advanced_toggle("--strict-fastpath", "on|off",
                       "fail on any [seppia:perf:warn] fast-path drop or fallback (default: off)",
                       &f.strict_fastpath, "on", is_toggle_token);
    ap.alias("--no-strict-fastpath", "--strict-fastpath", "off");
}

Options build_engine_options(const ArgParser& ap, const EngineFlags& f, bool default_kv_disk) {
    Options opt = options_from_env();

    if (!f.model.empty()) opt.model_path = f.model;
    if (ap.given("--profile")) {
        opt.preset = parse::named("--profile", f.profile, gpu::k_preset_names);
    }
    for (const std::string& raw : f.quant) {
        for (const std::string_view item : parse::split(raw, ',')) {
            const std::string_view part = parse::trim_ascii(item);
            if (part.empty()) parse::fail("--quant", raw, "empty entry in quantization spec");
            const std::size_t eq = part.find('=');
            if (eq == std::string_view::npos) {
                parse::fail("--quant", raw,
                            "expected component=format (dense, exl3-dense, drafter, kv, vision)");
            }
            std::string comp = parse::ascii_lower(parse::trim_ascii(part.substr(0, eq)));
            std::replace(comp.begin(), comp.end(), '_', '-');
            const std::string fmt = parse::ascii_lower(parse::trim_ascii(part.substr(eq + 1)));
            if (comp == "dense") {
                if (fmt == "native") {
                    opt.overrides.dense.reset();
                    opt.overrides.dense_repack = gpu::DenseRepackMode::native;
                } else if (fmt == "auto") {
                    opt.overrides.dense.reset();
                    opt.overrides.dense_repack = gpu::DenseRepackMode::auto_pick;
                } else {
                    const weights::DenseFormat df =
                        parse::named("--quant", raw, weights::k_dense_names, fmt);
                    opt.overrides.dense = df;
                    opt.overrides.dense_repack = (df == weights::DenseFormat::fp8)
                                                     ? gpu::DenseRepackMode::fp8
                                                     : gpu::DenseRepackMode::native;
                }
            } else if (comp == "exl3-dense") {
                opt.overrides.exl3_dense =
                    parse::named("--quant", raw, weights::k_exl3_dense_names, fmt);
            } else if (comp == "drafter" || comp == "draft") {
                opt.overrides.draft = parse::named("--quant", raw, k_drafter_quant_names, fmt);
            } else if (comp == "kv") {
                opt.overrides.kv = parse::named("--quant", raw, kv::k_format_names, fmt);
            } else if (comp == "vision") {
                opt.overrides.vision = parse::named("--quant", raw, gpu::k_vision_format_names, fmt);
            } else {
                parse::fail("--quant", raw,
                            "unknown component '" + comp +
                                "' (expected dense, exl3-dense, drafter, kv, vision)");
            }
        }
    }
    if (ap.given("--ctx")) opt.overrides.ctx = parse_ctx_limit(f.ctx);
    if (ap.given("--prefill-chunk")) opt.overrides.prefill_chunk_tokens = f.prefill_chunk;
    if (ap.given("--drafter")) {
        if (f.drafter == "auto") {
            opt.overrides.drafter.reset();
        } else {
            opt.overrides.drafter = parse::named("--drafter", f.drafter, draft::k_kind_names);
        }
    } else if (f.spec) {
        opt.overrides.drafter = draft::Kind::dspark;
    }
    if (ap.given("--drafter-path")) opt.drafter.weights_path = f.drafter_path;
    if (ap.given("--draft-shortlist")) opt.drafter.shortlist_path = f.draft_shortlist;
    if (ap.given("--suffix-corpus")) opt.drafter.suffix_corpus_path = f.suffix_corpus;
    if (opt.drafter.suffix_corpus_path.has_value() &&
        (opt.overrides.drafter == draft::Kind::none ||
         (opt.preset == gpu::Preset::none && !opt.overrides.drafter.has_value()))) {
        throw ArgError("--suffix-corpus needs a drafter: use --drafter auto|suffix|hybrid|dflash2, "
                       "not --drafter none or --profile none");
    }
    if (ap.given("--min-confidence")) {
        opt.drafter.min_confidence = static_cast<float>(f.min_confidence);
        opt.drafter.min_confidence_explicit = true;
    }
    if (ap.given("--draft-tokens")) {
        opt.drafter.max_tokens = f.draft_tokens;
        opt.drafter.max_tokens_explicit = true;
    }
    if (ap.given("--draft-experts")) opt.drafter.max_active_experts = f.draft_experts;
    if (ap.given("--draft-profile")) opt.drafter.expert_profile_path = os::path_from_utf8(f.draft_profile);
    if (ap.given("--prompt-skip")) {
        opt.allow_prompt_skip = parse_toggle_bool("--prompt-skip", f.prompt_skip);
    }
    if (ap.given("--embed-host")) {
        opt.overrides.is_embed_host = parse_tri_toggle("--embed-host", f.embed_host);
    }
    if (ap.given("--kv-grow")) {
        opt.kv_grow = parse_toggle_bool("--kv-grow", f.kv_grow);
    }
    if (ap.given("--vision")) {
        parse_vision_spec("--vision", f.vision, opt.overrides.vision_mode, opt.vision_path);
    }
    if (ap.given("--vision-path")) {
        if (f.vision_path.empty()) parse::fail("--vision-path", f.vision_path, "path must be non-empty");
        if (ap.given("--vision") && opt.overrides.vision_mode == gpu::VisionMode::off) {
            throw ArgError("--vision-path cannot be combined with --vision off");
        }
        opt.vision_path = os::path_from_utf8(f.vision_path);
        if (!opt.overrides.vision_mode.has_value() ||
            *opt.overrides.vision_mode == gpu::VisionMode::off) {
            opt.overrides.vision_mode = gpu::VisionMode::resident;
        }
    }
    if (ap.given("--ple-path")) opt.ple_path = f.ple_path;
    if (ap.given("--ple-io")) opt.ple_io = parse_ple_io("--ple-io", f.ple_io);
    if (ap.given("--ple-cache")) opt.ple_cache_bytes = parse_ple_cache("--ple-cache", f.ple_cache);
    for (const std::string& raw : f.extra_weights) {
        if (raw.empty()) parse::fail("--extra-weights", raw, "path must be non-empty");
        opt.extra_weights.push_back(os::path_from_utf8(raw));
    }
    if (f.verify_pack) opt.verify_pack = true;
    for (const std::string& raw : f.lora) {
        std::string path = raw;
        float scale = 1.0f;
        const std::size_t colon = raw.rfind(':');
        if (colon != std::string::npos && colon > 1 && colon + 1 < raw.size()) {
            const std::string tail = raw.substr(colon + 1);
            char* end = nullptr;
            const float v = std::strtof(tail.c_str(), &end);
            if (end != nullptr && end != tail.c_str() && *end == '\0') {
                if (!std::isfinite(v)) parse::fail("--lora", raw, "scale must be finite");
                path = raw.substr(0, colon);
                scale = v;
            }
        }
        if (path.empty()) parse::fail("--lora", raw, "expected PATH[:SCALE]");
        const std::filesystem::path lp = os::path_from_utf8(path);
        std::string id = os::path_utf8(lp.stem());
        if (id.empty()) id = path;
        opt.loras.push_back(LoraAdapterSpec{std::move(id), path, scale, LoraMode::folded});
    }
    if (ap.given("--layer-policy")) {
        auto saved_dir = opt.weight_overrides.quant_override_dir;
        opt.weight_overrides = weights::parse_overrides(f.layer_policy);
        if (!opt.weight_overrides.quant_override_dir.has_value()) {
            opt.weight_overrides.quant_override_dir = std::move(saved_dir);
        }
    }
    if (ap.given("--quant-override-dir")) opt.weight_overrides.quant_override_dir = f.quant_override_dir;
    if (ap.given("--ablate")) opt.edit.ablation_path = f.ablate;
    if (ap.given("--steer")) opt.edit.steer_path = f.steer;
    if (ap.given("--steer-scale")) opt.edit.steer_scale = static_cast<float>(f.steer_scale);
    if (ap.given("--control-vector")) {
        opt.edit.control_vectors.clear();
        for (const std::string& raw : f.control_vector) {
            append_control_vectors("--control-vector", raw, opt.edit.control_vectors);
        }
    }
    if (ap.given("--control-vector-layer-range")) {
        const auto [lo, hi] =
            parse_control_layer_range("--control-vector-layer-range", f.control_layer_range);
        opt.edit.control_layer_start = lo;
        opt.edit.control_layer_end = hi;
    }
    if (ap.given("--kv-host-budget")) parse_host_budget(f.kv_host_budget, opt.tier);
    if (ap.given("--vram-budget")) opt.vram_budget_bytes = parse_vram_budget("--vram-budget", f.vram_budget);
    if (ap.given("--vram-reserve")) {
        require_unit_suffix("--vram-reserve", f.vram_reserve, true);
        opt.vram_reserve_bytes = parse_vram_reserve("--vram-reserve", f.vram_reserve);
    } else if (ap.given("--vram-reserve-mib")) {
        opt.vram_reserve_bytes = parse_vram_reserve("--vram-reserve-mib", f.vram_reserve_mib);
    }
    if (ap.given("--moe-host-budget")) {
        require_unit_suffix("--moe-host-budget", f.moe_host_budget, true, true);
        opt.moe_host_bytes = parse_moe_host("--moe-host-budget", f.moe_host_budget);
    } else if (ap.given("--moe-host-mb")) {
        opt.moe_host_bytes = parse_moe_host("--moe-host-mb", f.moe_host_mb);
    }
    if (ap.given("--spill-mode")) {
        opt.spill_mode = parse::named("--spill-mode", f.spill_mode, k_spill_mode_names);
    }
    if (ap.given("--lm-head-q6")) {
        opt.lm_head_q6 = parse_toggle_bool("--lm-head-q6", f.lm_head_q6);
    }
    if (ap.given("--peer-gpus")) opt.peer_gpu_ids = parse_peer_gpus("--peer-gpus", f.peer_gpus);
    if (ap.given("--plan-reclaim")) {
        opt.plan_reclaim_bytes.clear();
        for (const std::string& raw : f.plan_reclaim) {
            const std::string_view trimmed = parse::trim_ascii(raw);
            if (const std::size_t colon = trimmed.find(':'); colon != std::string_view::npos) {
                require_unit_suffix("--plan-reclaim", trimmed.substr(colon + 1), true);
            }
            opt.plan_reclaim_bytes.push_back(parse_plan_reclaim("--plan-reclaim", raw));
        }
    } else if (ap.given("--plan-reclaim-mib")) {
        opt.plan_reclaim_bytes.clear();
        for (const std::string& raw : f.plan_reclaim_mib) {
            opt.plan_reclaim_bytes.push_back(parse_plan_reclaim("--plan-reclaim-mib", raw));
        }
    }
    bool kv_disk_disabled = false;
    if (ap.given("--kv-disk")) {
        const std::string v = parse::ascii_lower(f.kv_disk);
        if (v == "off") {
            kv_disk_disabled = true;
            opt.tier.disk_dir.reset();
            opt.tier.disk_budget_bytes.reset();
        } else {
            opt.tier.disk_dir = v == "auto" ? default_kv_disk_dir() : os::path_from_utf8(f.kv_disk);
        }
    }
    if (default_kv_disk && !kv_disk_disabled && !opt.tier.disk_dir.has_value()) {
        opt.tier.disk_dir = default_kv_disk_dir();
    }
    if (ap.given("--kv-disk-budget")) {
        if (!opt.tier.disk_dir.has_value()) {
            throw ArgError("--kv-disk-budget requires --kv-disk (or SEPPIA_KV_DISK_DIR)");
        }
        require_unit_suffix("--kv-disk-budget", f.kv_disk_budget, false);
        opt.tier.disk_budget_bytes = parse::bytes("--kv-disk-budget", f.kv_disk_budget);
    }
    if (opt.tier.disk_dir.has_value() && !opt.tier.disk_budget_bytes.has_value()) {
        opt.tier.disk_budget_bytes = tier::k_default_disk_budget_bytes;
    }
    if (ap.given("--min-park-tokens")) opt.tier.min_park_tokens = f.min_park_tokens;
    if (ap.given("--max-batch")) {
        const std::string v = parse::ascii_lower(parse::trim_ascii(f.max_batch));
        if (v == "auto") {
            opt.max_batch_slots = 0;
        } else {
            opt.max_batch_slots = parse::number<int>("--max-batch", f.max_batch, v);
            if (opt.max_batch_slots < 1 || opt.max_batch_slots > 64) {
                parse::fail("--max-batch", f.max_batch, "expected auto or 1..64");
            }
        }
    }
    if (ap.given("--cache-isolation")) {
        opt.cache_isolation =
            parse::named("--cache-isolation", f.cache_isolation, tier::k_cache_isolation_names);
    }
    if (ap.given("--itl-target-ms")) {
        if (f.itl_target_ms < 0) parse::fail("--itl-target-ms", std::to_string(f.itl_target_ms), "must be >= 0");
        opt.itl_target_ms = f.itl_target_ms;
    }
    if (ap.given("--multi-slot-spec")) {
        opt.use_multi_slot_spec = parse_toggle_bool("--multi-slot-spec", f.multi_slot_spec);
    }
    if (ap.given("--cuda-graphs")) {
        opt.use_cuda_graphs = parse_toggle_bool("--cuda-graphs", f.cuda_graphs);
    }
    if (ap.given("--strict-fastpath")) {
        opt.strict_fastpath = parse_toggle_bool("--strict-fastpath", f.strict_fastpath);
    }
    if (ap.given("--device")) opt.device_index = f.device;

    qcache::Config qc{};
    qc.enabled = !env::flag("SEPPIA_NO_QCACHE").value_or(false);
    if (const auto env_qc = env::flag("SEPPIA_QCACHE"); env_qc.has_value()) {
        qc.enabled = *env_qc;
    }
    qc.dir = qcache::default_dir();
    if (ap.given("--qcache-dir")) qc.dir = f.qcache_dir;
    if (ap.given("--qcache")) qc.enabled = parse_toggle_bool("--qcache", f.qcache);
    qcache::configure(std::move(qc));

    validate_options(opt);
    return opt;
}

void add_flags(ArgParser& ap, BenchFlags& f) {
    add_engine_flags(ap, f.engine);
    ap.section("bench options");
    ap.option("--suite", "SUITE", "benchmark suite: v3 (default), all, smoke, short, code, agent, long",
              &f.suite_spec);
    ap.option("--bench-dir", "DIR", "cache directory for llm-serving-bench v3.3 JSONL files", &f.bench_dir);
    ap.option("--limit", "N", "cap prompts per suite category / agent sessions (default: 0 = all)", &f.limit);
    ap.option("--lengths", "LIST", "comma-separated context lengths for long suite (e.g. 4096,32768 or 4K,32K)",
              &f.lengths_spec);
    ap.option("--repeat-long", "N", "repetitions for long windows > 32K (default: 1)", &f.repeat_long);
    ap.option("--json", "PATH", "write machine-readable JSON report to PATH", &f.json_out);
    ap.option("--tokens", "N", "maximum tokens generated per run (default: 512)", &f.tokens);
    ap.option("--runs", "N", "repetitions per prompt / window <= 32K (default: 3)", &f.runs);
    ap.option("--effort", "LEVEL", "reasoning effort (default: model default)", &f.effort);
    ap.option("--temperature", "F", "sampling temperature (default: 0.0)", &f.temperature);
    ap.option("--concurrency", "LIST", "comma-separated concurrency levels (e.g. 1,4,8,16)", &f.concurrency);
    ap.option("--requests", "N", "total requests per concurrency level (default: C)", &f.requests);
    ap.flag("--mixed-prefill", "mix staggered long prefills during concurrent decode", &f.mixed_prefill);
    ap.flag("--par-test", "verify concurrent greedy parity against C=1 reference", &f.par_test);
}

void check_flags(const BenchFlags& f) {
    if (f.tokens <= 0) throw std::invalid_argument("--tokens must be > 0");
    if (f.runs <= 0) throw std::invalid_argument("--runs must be > 0");
    if (f.repeat_long <= 0) throw std::invalid_argument("--repeat-long must be > 0");
    if (f.limit < 0) throw std::invalid_argument("--limit must be >= 0");
    if (f.requests < 0) throw std::invalid_argument("--requests must be >= 0");
    check_range(f.temperature, 0.0, 2.0, "--temperature must be in [0, 2]");
}

void add_flags(ArgParser& ap, ValidateFlags& f) {
    add_engine_flags(ap, f.engine);
    ap.section("validate options");
    ap.option("--golden", "DIR", "golden directory containing manifest.json", &f.golden);
    ap.option("--cases", "SUBSTR", "comma-separated case name substrings", &f.cases_filter);
    ap.option("--prompts", "FILE", "JSON prompt suite for logit recording or token dump", &f.prompts_path);
    ap.option("--record-logits", "PATH", "record full-vocab reference logits to PATH", &f.record_logits_path);
    ap.option("--compare-logits", "PATH", "compare full-vocab logits against recorded PATH",
              &f.compare_logits_path);
    ap.option("--verify-path", "FILE", "verify emitted token_ids in FILE against width-1 logits",
              &f.verify_path_file);
    ap.option("--decode-steps", "N", "greedy decode steps per prompt for --record-logits (default: 8)",
              &f.decode_steps);
    ap.option("--gen-tokens", "N", "generate up to N tokens per prompt in --prompts", &f.gen_tokens);
    ap.option("--effort", "LEVEL", "reasoning effort for --prompts (default: model default)", &f.effort);
    ap.option("--temperature", "F", "sampling temperature for --gen-tokens (default: 0.0)", &f.temperature);
    ap.option("--json", "PATH", "write JSON report to PATH", &f.json_out);
    ap.flag("--generate", "compare full Engine::generate() greedy tokens", &f.generate_mode);
    ap.option("--path", "N", "validate N-token greedy path against width-1 logits", &f.path_tokens);
    ap.option("--tie-margin", "X", "allowed logit gap on --path / --verify-path (default: 0.5)", &f.tie_margin);
    ap.option("--max-gap-rate", "R", "allowed gaps per 10,000 tokens above --tie-margin", &f.max_gap_rate);
    ap.option("--max-kl", "X", "per-stage KL limit (default: 0.25)", &f.max_kl);
    ap.option("--max-mean-kl", "X", "mean KL limit (default: 0.01)", &f.max_mean_kl);
    ap.option("--min-top1", "F", "minimum top-1 agreement (default: 0.95)", &f.min_top1);
    ap.exclusive({"--record-logits", "--compare-logits", "--verify-path", "--gen-tokens", "--generate",
                  "--path"});
}

void check_flags(const ArgParser& ap, const ValidateFlags& f) {
    if (f.decode_steps < 0) throw std::invalid_argument("--decode-steps must be >= 0");
    if (ap.given("--gen-tokens") && f.gen_tokens <= 0) throw std::invalid_argument("--gen-tokens must be > 0");
    if (ap.given("--path") && f.path_tokens <= 0) throw std::invalid_argument("--path must be > 0");
    check_range(f.temperature, 0.0, 2.0, "--temperature must be in [0, 2]");
    check_nonneg(f.tie_margin, "--tie-margin must be >= 0");
    if (ap.given("--max-gap-rate")) check_nonneg(f.max_gap_rate, "--max-gap-rate must be >= 0");
    check_nonneg(f.max_kl, "--max-kl must be >= 0");
    check_nonneg(f.max_mean_kl, "--max-mean-kl must be >= 0");
    check_range(f.min_top1, 0.0, 1.0, "--min-top1 must be in [0, 1]");
}

void add_flags(ArgParser& ap, WarmupFlags& f) {
    add_engine_flags(ap, f.engine);
    ap.section("warmup options");
    ap.option("--preset", "NAME", "built-in prefix: opencode, opencode-build, opencode-plan, none", &f.preset,
              {"opencode", "opencode-build", "opencode-plan", "none"});
    ap.option("--messages", "FILE", "OpenAI request JSON {messages|system, tools} to warm instead",
              &f.messages);
    ap.exclusive({"--preset", "--messages"});
    ap.option("--effort", "LEVEL", "reasoning_effort the client sends (default: template default)", &f.effort);
    ap.flag("--dry-run", "render and count the prefix tokens without loading the GPU", &f.dry_run);
}

void check_flags(const ArgParser& ap, const WarmupFlags& f, const Options& opt) {
    if (opt.model_path.empty()) throw std::invalid_argument("MODEL is required");
    if (ap.given("--kv-disk") && parse::ascii_lower(f.engine.kv_disk) == "off") {
        throw std::invalid_argument("--kv-disk off is not valid for warmup");
    }
}

void add_flags(ArgParser& ap, DoctorFlags& f) {
    ap.positional("MODEL", "model directory or .gguf to inspect (optional)", &f.model, false);
    ap.option("--device", "N", "CUDA device index (default: 0)", &f.device);
    ap.flag("--json", "emit report as JSON", &f.json_out);
}

void check_flags(const DoctorFlags& f) {
    if (f.device < 0) throw std::invalid_argument("--device must be >= 0");
}

}
