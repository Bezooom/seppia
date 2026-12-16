#include "cli/args.h"
#include "cli/bench_suite.h"
#include "cli/commands.h"
#include "cli/ppl_eval.h"
#include "core/math.h"
#include "engine/validate.h"
#include "seppia/engine.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::cli {
namespace {

struct PplArgs {
    std::string corpus_path;
    std::string out_path;
    std::string domains_filter;
    int window = 0;
    int stride = 0;
    int max_tokens = 0;
    int prefill_eval_stride = 0;
    int prefill_tail_tokens = 0;
    bool add_bos = false;
    bool allow_special = false;
};

struct DomainAgg {
    int docs = 0;
    std::size_t tokens = 0;
    ppl_eval::KahanSum nll;
};

struct DocScore {
    std::size_t scored_tokens = 0;
    std::size_t prefill_tokens = 0;
    ppl_eval::KahanSum nll;
};

struct EvalResult {
    int window = 0;
    int stride = 0;
    int vocab_size = 0;
    int total_docs = 0;
    std::size_t total_tokens = 0;
    std::size_t total_prefill_tokens = 0;
    double elapsed_s = 0.0;
    uint64_t corpus_digest = math::k_fnv1a64_offset;
    std::string eval_mode;
    ppl_eval::KahanSum total_nll;
    std::map<std::string, DomainAgg> by_domain;
    nlohmann::ordered_json doc_reports = nlohmann::ordered_json::array();
};

void bind_ppl_flags(ArgParser& ap, EngineFlags& ef, PplArgs& args) {
    add_engine_flags(ap, ef);
    ap.section("ppl options");
    ap.option("--corpus", "FILE", "JSON corpus ([{domain, text|token_ids}]) or plain text file",
              &args.corpus_path);
    ap.alias("--file", "--corpus");
    ap.option("--out", "PATH", "write per-domain and per-document JSON metrics to PATH",
              &args.out_path);
    ap.alias("--json", "--out");
    ap.option("--window", "N", "sliding-window context length (default: model --ctx)",
              &args.window);
    ap.option("--stride", "N", "sliding-window stride for sequences > window (default: window/2)",
              &args.stride);
    ap.option("--max-tokens", "N", "cap total scored tokens across the corpus (0 = unlimited)",
              &args.max_tokens);
    ap.option("--prefill-eval", "S",
              "prefill-path NLL mode: prefill prefixes ending at eval_start + i*S (0 = off)",
              &args.prefill_eval_stride);
    ap.option("--prefill-tail", "N",
              "prefill-conditioned decode mode: prefill prefix then score last N tokens (0 = off)",
              &args.prefill_tail_tokens);
    ap.option("--domains", "SUBSTR", "comma-separated domain substring filter",
              &args.domains_filter);
    ap.flag("--add-bos", "prepend model BOS token to text documents when missing", &args.add_bos);
    ap.flag("--special", "parse special/added tokens when encoding text documents",
            &args.allow_special);
}

bool validate_ppl_args(const ArgParser& ap, const Options& opt, const PplArgs& args) {
    if (opt.model_path.empty() || args.corpus_path.empty()) {
        std::cerr << ap.usage() << "seppia ppl: error: MODEL and --corpus FILE are required\n";
        return false;
    }
    if (args.window < 0 || args.stride < 0 || args.max_tokens < 0) {
        std::cerr << "seppia ppl: error: --window, --stride, and --max-tokens must be >= 0\n";
        return false;
    }
    if (args.prefill_eval_stride < 0 || args.prefill_tail_tokens < 0 ||
        (args.prefill_eval_stride > 0 && args.prefill_tail_tokens > 0)) {
        std::cerr << "seppia ppl: error: invalid --prefill-eval / --prefill-tail options\n";
        return false;
    }
    return true;
}

std::vector<int32_t> resolve_doc_tokens(const ppl_eval::CorpusDoc& doc,
                                        const std::optional<text::Tokenizer>& tok,
                                        bool allow_special, bool add_bos) {
    if (doc.has_token_ids) return doc.token_ids;
    std::vector<int32_t> ids = tok->encode(doc.text, allow_special);
    if (add_bos && tok->bos_token_id().has_value()) {
        const int32_t bos = *tok->bos_token_id();
        if (ids.empty() || ids.front() != bos) ids.insert(ids.begin(), bos);
    }
    return ids;
}

void validate_token_ids(std::span<const int32_t> ids, int vocab_size, std::string_view doc_id) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || ids[i] >= vocab_size) {
            throw std::out_of_range("doc '" + std::string(doc_id) + "' token[" +
                                    std::to_string(i) + "]=" + std::to_string(ids[i]) +
                                    " out of vocab range [0, " + std::to_string(vocab_size) + ")");
        }
    }
}

DocScore score_spans(validate::LogitsSession& session, std::span<const int32_t> ids,
                     std::span<const ppl_eval::EvalSpan> spans) {
    DocScore out;
    auto record = [&](const std::vector<float>& logits, int32_t target) {
        out.nll.add(ppl_eval::cross_entropy_nll(logits, target));
        ++out.scored_tokens;
    };
    for (const ppl_eval::EvalSpan& sp : spans) {
        const std::size_t prefix_len = sp.start_t - sp.win_start;
        std::vector<float> logits = session.prefill_logits(ids.subspan(sp.win_start, prefix_len));
        out.prefill_tokens += prefix_len;
        record(logits, ids[sp.start_t]);
        for (std::size_t t = sp.start_t + 1; t < sp.win_end; ++t) {
            const int rel_pos = static_cast<int>((t - 1) - sp.win_start);
            logits = session.decode_logits(ids[t - 1], rel_pos);
            record(logits, ids[t]);
        }
    }
    return out;
}

std::optional<text::Tokenizer> load_tokenizer_if_needed(
    const std::filesystem::path& model_path, std::span<const ppl_eval::CorpusDoc> docs,
    std::span<const std::string> filters) {
    for (const ppl_eval::CorpusDoc& d : docs) {
        if (ppl_eval::domain_selected(d.domain, filters) && !d.has_token_ids) {
            return text::Tokenizer::load(model_path);
        }
    }
    return std::nullopt;
}

EvalResult evaluate_corpus(const Options& opt, const PplArgs& args,
                           std::span<const ppl_eval::CorpusDoc> docs,
                           std::span<const std::string> filters) {
    const std::optional<text::Tokenizer> tok =
        load_tokenizer_if_needed(opt.model_path, docs, filters);
    validate::LogitsSession session(opt);
    const int max_ctx = session.max_ctx_tokens();
    if (max_ctx < 2) throw std::runtime_error("seppia ppl requires max_ctx >= 2");

    EvalResult res;
    res.window = args.window > 0 ? std::clamp(args.window, 2, max_ctx) : max_ctx;
    res.stride = args.stride > 0 ? std::clamp(args.stride, 1, res.window - 1)
                                 : std::max(1, res.window / 2);
    res.vocab_size = session.vocab_size();
    res.eval_mode = args.prefill_eval_stride > 0
                        ? "prefill_eval"
                        : (args.prefill_tail_tokens > 0 ? "prefill_tail" : "decode");
    const std::size_t max_tokens =
        args.max_tokens > 0 ? static_cast<std::size_t>(args.max_tokens) : std::size_t{0};

    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t di = 0; di < docs.size(); ++di) {
        const ppl_eval::CorpusDoc& doc = docs[di];
        if (!ppl_eval::domain_selected(doc.domain, filters)) continue;
        if (max_tokens > 0 && res.total_tokens >= max_tokens) break;

        const std::vector<int32_t> ids =
            resolve_doc_tokens(doc, tok, args.allow_special, args.add_bos);
        const ppl_eval::WindowPlan plan{
            static_cast<std::size_t>(res.window),
            static_cast<std::size_t>(res.stride),
            static_cast<std::size_t>(args.prefill_eval_stride),
            static_cast<std::size_t>(args.prefill_tail_tokens),
            max_tokens > 0 ? (max_tokens - res.total_tokens) : std::size_t{0},
        };
        const std::vector<ppl_eval::EvalSpan> spans =
            ppl_eval::plan_spans(ids.size(), doc.eval_start, plan);
        if (spans.empty()) continue;

        validate_token_ids(ids, res.vocab_size, doc.id);
        const DocScore sc = score_spans(session, ids, spans);
        const uint64_t doc_digest = ppl_eval::digest_tokens(ids);
        res.corpus_digest = math::hash_combine(res.corpus_digest, doc_digest);
        ++res.total_docs;
        res.total_tokens += sc.scored_tokens;
        res.total_prefill_tokens += sc.prefill_tokens;
        res.total_nll.add(sc.nll.sum);

        DomainAgg& agg = res.by_domain[doc.domain];
        ++agg.docs;
        agg.tokens += sc.scored_tokens;
        agg.nll.add(sc.nll.sum);

        const double d_mean = sc.nll.sum / static_cast<double>(sc.scored_tokens);
        res.doc_reports.push_back(
            {{"index", di},
             {"id", doc.id},
             {"domain", doc.domain},
             {"total_tokens", ids.size()},
             {"token_ids_fnv1a64", ppl_eval::format_hex64(doc_digest)},
             {"eval_start", std::clamp<std::size_t>(doc.eval_start, 1, ids.size())},
             {"scored_tokens", sc.scored_tokens},
             {"sum_nll", sc.nll.sum},
             {"mean_nll", d_mean},
             {"ppl", std::exp(d_mean)}});
    }
    res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

nlohmann::ordered_json print_domain_summary(const std::map<std::string, DomainAgg>& by_domain) {
    std::printf("%-24s %6s %10s %12s %12s\n", "domain", "docs", "tokens", "mean_nll", "ppl");
    nlohmann::ordered_json reports = nlohmann::ordered_json::array();
    for (const auto& [name, agg] : by_domain) {
        const double mean_nll =
            agg.tokens > 0 ? agg.nll.sum / static_cast<double>(agg.tokens) : 0.0;
        const double d_ppl = std::exp(mean_nll);
        std::printf("%-24s %6d %10zu %12.6f %12.6f\n", name.c_str(), agg.docs, agg.tokens,
                    mean_nll, d_ppl);
        reports.push_back({{"domain", name},
                           {"docs", agg.docs},
                           {"tokens", agg.tokens},
                           {"sum_nll", agg.nll.sum},
                           {"mean_nll", mean_nll},
                           {"ppl", d_ppl}});
    }
    return reports;
}

void emit_ppl_report(const Options& opt, const PplArgs& args, EvalResult& res) {
    const double overall_mean = res.total_nll.sum / static_cast<double>(res.total_tokens);
    const double overall_ppl = std::exp(overall_mean);
    const double tok_per_s =
        res.elapsed_s > 0.0 ? static_cast<double>(res.total_tokens) / res.elapsed_s : 0.0;
    nlohmann::ordered_json domain_reports = print_domain_summary(res.by_domain);
    std::printf("%-24s %6d %10zu %12.6f %12.6f  (%.2fs, %.1f tok/s, mode=%s, win=%d, stride=%d)\n",
                "OVERALL", res.total_docs, res.total_tokens, overall_mean, overall_ppl,
                res.elapsed_s, tok_per_s, res.eval_mode.c_str(), res.window, res.stride);

    if (args.out_path.empty()) return;
    bench::write_json(args.out_path,
                      {{"model", opt.model_path.string()},
                       {"corpus", args.corpus_path},
                       {"mode", res.eval_mode},
                       {"prefill_eval_stride", args.prefill_eval_stride},
                       {"prefill_tail_tokens", args.prefill_tail_tokens},
                       {"prefill_tokens_processed", res.total_prefill_tokens},
                       {"corpus_token_ids_fnv1a64", ppl_eval::format_hex64(res.corpus_digest)},
                       {"vocab_size", res.vocab_size},
                       {"window", res.window},
                       {"stride", res.stride},
                       {"docs", res.total_docs},
                       {"tokens", res.total_tokens},
                       {"sum_nll", res.total_nll.sum},
                       {"mean_nll", overall_mean},
                       {"ppl", overall_ppl},
                       {"elapsed_s", res.elapsed_s},
                       {"tok_per_s", tok_per_s},
                       {"domains", std::move(domain_reports)},
                       {"documents", std::move(res.doc_reports)}});
}

}  // namespace

int ppl(int argc, char** argv) {
    EngineFlags ef;
    PplArgs args;
    ArgParser ap("seppia ppl",
                 "Compute exact teacher-forced cross-entropy NLL and perplexity via LogitsSession.");
    bind_ppl_flags(ap, ef, args);
    ap.parse(argc, argv);

    try {
        Options opt = build_engine_options(ap, ef);
        if (!validate_ppl_args(ap, opt, args)) return 2;

        opt.overrides.drafter = draft::Kind::none;
        if (!ap.given("--vision")) opt.overrides.vision_mode = gpu::VisionMode::off;

        const std::vector<ppl_eval::CorpusDoc> docs = ppl_eval::load_corpus(args.corpus_path);
        const std::vector<std::string> filters = ppl_eval::split_csv(args.domains_filter);
        EvalResult res = evaluate_corpus(opt, args, docs, filters);
        if (res.total_tokens == 0) {
            std::fprintf(stderr, "seppia ppl: no scoreable tokens found in %s\n",
                         args.corpus_path.c_str());
            return 1;
        }
        emit_ppl_report(opt, args, res);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "seppia ppl: %s\n", e.what());
        return 1;
    }
}

}  // namespace seppia::cli
