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

bool one_of(std::string_view value, std::initializer_list<std::string_view> names) {
    const std::string lower = parse::ascii_lower(value);
    return std::find(names.begin(), names.end(), lower) != names.end();
}

bool is_signed_int_token(std::string_view value) noexcept {
    const std::string_view trimmed = parse::trim_ascii(value);
    if (trimmed.empty()) return false;
    std::size_t idx = (trimmed[0] == '-' || trimmed[0] == '+') ? 1 : 0;
    if (idx >= trimmed.size()) return false;
    for (; idx < trimmed.size(); ++idx) {
        if (!std::isdigit(static_cast<unsigned char>(trimmed[idx]))) return false;
    }
    return true;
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
              "                        dense={bf16,fp8,int8,int4}\n"
              "                        exl3_dense={" + join_names(weights::k_exl3_dense_names) + "}\n"
              "                        draft={int4,int8,bf16}\n"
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
    ap.toggle("--vision", "auto|on|off|PATH",
              "vision tower; PATH selects an mmproj-*.gguf sidecar or Safetensors dir",
              &f.vision, "on", [](std::string_view v) {
                  if (one_of(v, {"auto", "on", "off"})) return true;
                  std::error_code ec;
                  const std::filesystem::path p = os::path_from_utf8(v);
                  return parse::ascii_lower(v).ends_with(".gguf") ||
                         std::filesystem::is_regular_file(p, ec) ||
                         std::filesystem::is_directory(p, ec);
              });
    ap.alias("--no-vision", "--vision", "off");
    ap.alias("--vision-path", "--vision");
    ap.alias("--mmproj", "--vision");
    ap.toggle("--embed-host", "auto|on|off", "BF16 embedding table in pinned host RAM (bare: on)",
              &f.embed_host, "on", [](std::string_view v) { return one_of(v, {"auto", "on", "off"}); });
    ap.alias("--no-embed-host", "--embed-host", "off");
    ap.toggle("--kv-grow", "on|off", "grow KV cache on demand via CUDA VMM (default: on, bare: on)",
              &f.kv_grow, "on", [](std::string_view v) { return one_of(v, {"on", "off"}); });
    ap.alias("--no-kv-grow", "--kv-grow", "off");
    ap.option("--kv-host-budget", "SIZE|auto|off", "pinned host-RAM KV parking budget", &f.kv_host_budget);
    ap.option("--vram-budget", "SIZE|auto",
              "VRAM cap, e.g. 8gb, 12gb, 16gb (auto: free VRAM); MoE experts spill to pinned host RAM",
              &f.vram_budget);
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
    ap.advanced_option("--moe-host-mb", "MiB|SIZE|auto|off",
                       "MoE expert bytes kept in pinned host RAM (auto: fit --vram-budget)",
                       &f.moe_host_mb);
    ap.advanced_option("--min-confidence", "F",
                       "minimum draft token probability threshold [0, 1] (0 disables adaptive cutoff)",
                       &f.min_confidence);
    ap.advanced_option("--draft-tokens", "N",
                       "maximum speculative draft tokens per round [1, 16] "
                       "(clamped per drafter: <=7 for dspark/mtp/suffix, <=block_size-1 for dflash2)",
                       &f.draft_tokens);
    ap.advanced_option("--draft-shortlist", "PATH", "custom uint32 draft shortlist binary for DSpark",
                       &f.draft_shortlist);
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
    ap.advanced_flag("--no-multi-slot-spec", "disable multi-slot speculative decoding", &f.no_multi_slot_spec);
    ap.advanced_option("--qcache-dir", "DIR", "on-disk quantized dense weight cache directory", &f.qcache_dir);
    ap.advanced_flag("--no-qcache", "disable on-disk quantized dense weight cache", &f.no_qcache);
    ap.advanced_flag("--no-cuda-graphs", "disable CUDA graph capture and replay", &f.no_cuda_graphs);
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
                            "expected component=format (dense, exl3_dense, draft, kv, vision)");
            }
            const std::string comp = parse::ascii_lower(parse::trim_ascii(part.substr(0, eq)));
            const std::string fmt = parse::ascii_lower(parse::trim_ascii(part.substr(eq + 1)));
            if (comp == "dense") {
                opt.overrides.dense = parse::named("--quant", raw, weights::k_dense_names, fmt);
            } else if (comp == "exl3_dense") {
                opt.overrides.exl3_dense =
                    parse::named("--quant", raw, weights::k_exl3_dense_names, fmt);
            } else if (comp == "draft") {
                opt.overrides.draft = parse::named("--quant", raw, weights::k_dense_names, fmt);
            } else if (comp == "kv") {
                opt.overrides.kv = parse::named("--quant", raw, kv::k_format_names, fmt);
            } else if (comp == "vision") {
                opt.overrides.vision = parse::named("--quant", raw, gpu::k_vision_format_names, fmt);
            } else {
                parse::fail("--quant", raw,
                            "unknown component '" + comp +
                                "' (expected dense, exl3_dense, draft, kv, vision)");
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
    if (ap.given("--embed-host")) {
        const std::string v = parse::ascii_lower(f.embed_host);
        if (v == "on") opt.overrides.is_embed_host = true;
        else if (v == "off") opt.overrides.is_embed_host = false;
        else if (v == "auto") opt.overrides.is_embed_host.reset();
        else parse::fail("--embed-host", f.embed_host, "expected auto, on, or off");
    }
    if (ap.given("--kv-grow")) {
        const std::string v = parse::ascii_lower(f.kv_grow);
        if (v == "on") opt.kv_grow = true;
        else if (v == "off") opt.kv_grow = false;
        else parse::fail("--kv-grow", f.kv_grow, "expected on or off");
    }
    if (ap.given("--vision")) {
        const std::string v = parse::ascii_lower(f.vision);
        if (v == "on") opt.overrides.has_vision = true;
        else if (v == "off") opt.overrides.has_vision = false;
        else if (v == "auto") opt.overrides.has_vision.reset();
        else {
            opt.vision_path = f.vision;
            opt.overrides.has_vision = true;
        }
    }
    if (ap.given("--ple-path")) opt.ple_path = f.ple_path;
    if (ap.given("--ple-io")) opt.ple_io = parse_ple_io("--ple-io", f.ple_io);
    if (ap.given("--ple-cache")) opt.ple_cache_bytes = parse_ple_cache("--ple-cache", f.ple_cache);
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
        opt.loras.emplace_back(path, scale);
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
    if (ap.given("--moe-host-mb")) opt.moe_host_bytes = parse_moe_host("--moe-host-mb", f.moe_host_mb);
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
    if (f.no_multi_slot_spec) opt.use_multi_slot_spec = false;
    if (f.no_cuda_graphs) opt.use_cuda_graphs = false;
    if (ap.given("--device")) opt.device_index = f.device;

    qcache::Config qc{};
    qc.enabled = !env::flag("SEPPIA_NO_QCACHE").value_or(false);
    qc.dir = qcache::default_dir();
    if (ap.given("--qcache-dir")) qc.dir = f.qcache_dir;
    if (f.no_qcache) qc.enabled = false;
    qcache::configure(std::move(qc));

    validate_options(opt);
    return opt;
}

void add_flags(ArgParser& ap, ServeFlags& f) {
    add_engine_flags(ap, f.engine);
    ap.section("serve options");
    ap.option("--host", "ADDR", "address to bind (default: 127.0.0.1)", &f.host);
    ap.option("--port", "PORT", "port to listen on (default: 8003)", &f.port);
    ap.option("--listen", "HOST:PORT", "combined host:port or [ipv6]:port listen address", &f.listen);
    ap.option("--admin-host", "ADDR", "address for isolated admin/HUD/metrics listener (default: 127.0.0.1)",
              &f.admin_host);
    ap.option("--admin-port", "PORT", "isolated port for admin/HUD/metrics routes (default: 0 = shared)",
              &f.admin_port);
    ap.option("--api-key", "KEY", "require this key on protected API/admin routes (default: no auth)",
              &f.api_key);
    ap.option("--api-key-file", "PATH", "read the key from a file, keeping it out of the process list",
              &f.api_key_file);
    ap.option("--model", "ID=PATH[:cards=0]", "repeatable multi-model catalog entry", &f.models);
    ap.option("--models-config", "JSON", "JSON catalog file describing multiple models", &f.models_config);
    ap.option("--max-loaded-models", "N", "maximum simultaneously loaded models (default: 1)",
              &f.max_loaded_models);
    ap.option("--model-cache", "SIZE", "Linux VMM RAM parking budget for evicted models (default: 0)",
              &f.model_cache);
    ap.option("--queue-timeout-s", "S", "max wait seconds for queued model swap (default: 60)",
              &f.queue_timeout_s);
    ap.option("--drain-timeout-s", "S", "graceful shutdown drain timeout in seconds (default: 30)",
              &f.drain_timeout_s);
    ap.advanced_option("--max-connections", "N", "maximum concurrent TCP connections (default: 1024)",
                       &f.max_connections);
    ap.advanced_option("--max-queue", "N", "waiting requests allowed behind active job (default: 64)",
                       &f.max_queue);
    ap.flag("--zdr", "zero data retention: disable request logging and KV disk cache", &f.zdr);
    ap.advanced_option("--max-model-len", "N", "override API context limit", &f.max_model_len);
    ap.option("--model-id", "NAME", "model name reported by API", &f.model_id);
    ap.option("--log-level", "LEVEL", "TRACE, DEBUG, INFO, WARN, ERROR, OFF (default: INFO)", &f.log_level);
    ap.advanced_flag("--no-banner", "suppress startup banner", &f.no_banner);
    ap.flag("--hud", "live console panel instead of per-request log lines", &f.hud);
    ap.option("--cors-origin", "ORIGIN", "CORS Access-Control-Allow-Origin (default: *, 'off' to disable)",
              &f.cors_origin);
    ap.option("--temperature", "F", "default sampling temperature [0, 2]", &f.temperature);
    ap.option("--top-p", "F", "default nucleus sampling top_p (0, 1]", &f.top_p);
    ap.option("--top-k", "N", "default top_k (0 = off)", &f.top_k);
    ap.option("--min-p", "F", "default min_p [0, 1] (0 = off)", &f.min_p);
    ap.option("--presence-penalty", "F", "default presence_penalty [-2, 2]", &f.presence_penalty);
    ap.option("--frequency-penalty", "F", "default frequency_penalty [-2, 2]", &f.frequency_penalty);
    ap.option("--repeat-penalty", "F", "default repeat_penalty (> 0, 1 = off)", &f.repeat_penalty);
    ap.option("--repeat-last-n", "N", "default repeat_last_n (-1 = prompt+gen, 0 = all gen, >0 = window)",
              &f.repeat_last_n);
    ap.toggle("--structured-outputs", "on|off",
              "enforce response_format JSON schemas via XGrammar (default: on)",
              &f.structured_outputs_opt, "on", [](std::string_view v) { return one_of(v, {"on", "off"}); });
    ap.alias("--no-structured-outputs", "--structured-outputs", "off");
    ap.option("--thinking-answer-reserve", "N",
              "tokens reserved for final answer when thinking is enabled (default: 0 = off)",
              &f.thinking_answer_reserve_tokens);
    ap.toggle("--thinking-loop-guard", "off|on|N",
              "force-close thinking on repeated N-gram [8, 128] (default: on = 32, off/0 disables)",
              &f.thinking_loop_guard_opt, "on",
              [](std::string_view v) { return one_of(v, {"off", "on"}) || is_signed_int_token(v); });
    ap.option("--thinking-close-note", "TEXT",
              "text inserted before </think> on thinking budget close (\"\" for raw </think>)",
              &f.thinking_close_note);
    ap.option("--thinking-loop-note", "TEXT",
              "text inserted before </think> on thinking loop close (\"\" for raw </think>)",
              &f.thinking_loop_note);
    ap.advanced_option("--image-max-tokens", "N", "max tokens (40x40 tiles) per single image (default: 4096)",
                       &f.image_max_tokens);
    ap.advanced_option("--max-images", "N", "max images per request; extras omitted with a note (default: 16)",
                       &f.max_images);
    ap.advanced_option("--max-image-tokens", "N",
                       "max total image tokens across all images in a request (default: 32768)",
                       &f.max_image_tokens);
}

void check_flags(const ArgParser& ap, const ServeFlags& f, int max_single_image_tokens) {
    if (f.image_max_tokens < 1 || f.image_max_tokens > max_single_image_tokens || f.max_images < 0 ||
        f.max_image_tokens < 0) {
        throw std::invalid_argument("invalid image limits");
    }
    if (f.max_model_len < 0) throw std::invalid_argument("--max-model-len must be >= 0");
    if (f.cors_origin.find_first_of(std::string_view("\r\n\0", 3)) != std::string::npos) {
        throw std::invalid_argument("--cors-origin must not contain CR, LF, or NUL");
    }
    if (ap.given("--temperature")) check_range(f.temperature, 0.0, 2.0, "--temperature must be in [0, 2]");
    if (ap.given("--top-p") && !(f.top_p > 0.0 && f.top_p <= 1.0)) {
        throw std::invalid_argument("--top-p must be in (0, 1]");
    }
    if (ap.given("--top-k") && f.top_k < 0) throw std::invalid_argument("--top-k must be >= 0 (0 = off)");
    if (ap.given("--min-p")) check_range(f.min_p, 0.0, 1.0, "--min-p must be in [0, 1]");
    if (ap.given("--presence-penalty")) {
        check_range(f.presence_penalty, -2.0, 2.0, "--presence-penalty must be in [-2, 2]");
    }
    if (ap.given("--frequency-penalty")) {
        check_range(f.frequency_penalty, -2.0, 2.0, "--frequency-penalty must be in [-2, 2]");
    }
    if (ap.given("--repeat-penalty") && !(f.repeat_penalty > 0.0 && std::isfinite(f.repeat_penalty))) {
        throw std::invalid_argument("--repeat-penalty must be > 0");
    }
    if (ap.given("--repeat-last-n") && f.repeat_last_n < -1) {
        throw std::invalid_argument("--repeat-last-n must be >= -1");
    }
    if (f.max_queue < 0 || f.port < 0 || f.port > 65535) {
        throw std::invalid_argument("invalid --port or --max-queue");
    }
    if (f.admin_port < 0 || f.admin_port > 65535) {
        throw std::invalid_argument("--admin-port must be in [0, 65535]");
    }
    if (!f.listen.empty()) (void)parse_listen_addr(f.listen);
    if (f.max_connections < 1) throw std::invalid_argument("--max-connections must be >= 1");
    if (f.max_loaded_models < 1) throw std::invalid_argument("--max-loaded-models must be >= 1");
    if (!(f.queue_timeout_s > 0.0) || !std::isfinite(f.queue_timeout_s)) {
        throw std::invalid_argument("--queue-timeout-s must be > 0");
    }
    if (f.drain_timeout_s < 0.0 || !std::isfinite(f.drain_timeout_s)) {
        throw std::invalid_argument("--drain-timeout-s must be >= 0");
    }
    if (!f.model_cache.empty()) (void)parse::bytes("--model-cache", f.model_cache);
    if (!one_of(parse::trim_ascii(f.structured_outputs_opt), {"on", "off"})) {
        throw std::invalid_argument("--structured-outputs must be 'on' or 'off'");
    }
    if (f.thinking_answer_reserve_tokens < 0) {
        throw std::invalid_argument("--thinking-answer-reserve must be >= 0");
    }
    (void)parse_thinking_loop_guard(f.thinking_loop_guard_opt);
}

std::pair<std::string, int> parse_listen_addr(std::string_view addr) {
    const std::string_view trimmed = parse::trim_ascii(addr);
    if (trimmed.empty()) throw std::invalid_argument("--listen requires <host:port>");
    std::string host;
    std::string_view port_sv;
    if (trimmed.front() == '[') {
        const std::size_t close = trimmed.find(']');
        if (close == std::string_view::npos || close + 2 > trimmed.size() ||
            trimmed[close + 1] != ':') {
            throw std::invalid_argument("--listen IPv6 address must be [host]:port");
        }
        host = std::string(trimmed.substr(1, close - 1));
        port_sv = trimmed.substr(close + 2);
    } else {
        const std::size_t colon = trimmed.rfind(':');
        if (colon == std::string_view::npos) {
            throw std::invalid_argument("--listen requires <host:port>");
        }
        host = std::string(trimmed.substr(0, colon));
        port_sv = trimmed.substr(colon + 1);
    }
    if (host.empty()) host = "0.0.0.0";
    const int port = parse::number<int>("--listen", trimmed, port_sv);
    if (port < 0 || port > 65535) throw std::invalid_argument("--listen port must be in 0..65535");
    return {std::move(host), port};
}

int parse_thinking_loop_guard(std::string_view value) {
    const std::string_view trimmed = parse::trim_ascii(value);
    const std::string lower = parse::ascii_lower(trimmed);
    if (lower == "off") return 0;
    if (lower == "on") return text::k_default_thinking_loop_ngram_tokens;
    const int n = parse::number<int>("--thinking-loop-guard", value, trimmed);
    if (n == 0) return 0;
    if (n < text::k_min_thinking_loop_ngram_tokens || n > text::k_max_thinking_loop_ngram_tokens) {
        throw std::invalid_argument("--thinking-loop-guard must be 'off', 'on', 0, or in [8, 128]");
    }
    return n;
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
