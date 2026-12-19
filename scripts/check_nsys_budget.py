#!/usr/bin/env python3
"""Seppia nsys (--cuda-graph-trace=node) SQLite regression & forbidden-kernel gate."""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

CATEGORIES = ("moe_up", "moe_down", "gdn", "dense", "hc_norm", "qsa_attn", "lm_head", "dflash2", "other")

# (rule_name, regex, reason, kind: "fallback" | "pruned_head" | "decode_prefill")
DEFAULT_RULES: tuple[tuple[str, str, str, str], ...] = (
    ("pad_bf16_n", r"pad_bf16_n", "unnecessary BF16 weight copy/pad during decode", "fallback"),
    ("dequant_decode", r"dequant_8bit_rows|dequant_s8tc_bf16", "weight dequant fallback during decode", "fallback"),
    ("cublaslt_decode", r"cublasLt::|ampere_(?:bf16_)?s168(?:16|8)gemm|cutlass::Kernel2", "cuBLASLt/CUTLASS fallback in M<=32 decode", "fallback"),
    ("unpruned_head", r"s8tc_q6k_argmax|s8tc_q6k_topk", "full-vocab LM head ran instead of pruned_unembed", "pruned_head"),
    ("decode_prefill_gdn", r"prefill_scan_wy", "mid-decode GDN WY re-prefill storm", "decode_prefill"),
    ("decode_prefill_moe", r"wgemm_q8", "mid-decode MoE prefill GEMM storm", "decode_prefill"),
)

_CAT_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("dflash2", ("seppia::dflash2::",), ("dflash2", "block_attention_", "int4_g32_gemv", "int4_gemv_swiglu", "grouped_conv", "q4_topk_mma", "q4_hot_tail", "selector_tree", "selector_walk", "topk_stage2", "fused_qkv_norm_rope", "fused_kv_norm_rope_store", "gather_pred_rows", "override_draft_tokens", "set_params_kernel", "set_commit_pos_kernel", "mtp_gather_slot_hc", "mtp_gather_step", "mtp_scatter_draft", "mtp_sample_batch")),
    ("moe_up", (), ("moe_up", "wgemm_q8", "router_softmax", "route_smem", "topk_generic", "moe_ring")),
    ("moe_down", (), ("moe_down", "combine_vec_", "moe_merge")),
    ("lm_head", ("seppia::kernels::head::",), ("s8tc_q6k_argmax", "s8tc_q6k_topk", "s8tc_argmax_merge", "quantize_x_q8_topk_s8tc", "pruned_head", "pruned_unembed", "argmax_fast", "sample_slots", "apply_bitmask", "greedy_accept", "verify_accept", "verify_coupled")),
    ("gdn", ("seppia::kernels::gdn::",), ("gdn_", "conv1d_", "recurrent_step_", "prefill_scan_wy", "prefill_prep_wy", "prefill_chunk32", "commit_rec_", "commit_conv_", "rms_norm_gated_sigmoid")),
    ("qsa_attn", ("seppia::kernels::attn::",), ("qsa_", "gqa_", "pack_gqa_", "patch_block_tables", "flash_attn")),
    ("hc_norm", ("seppia::kernels::norm::",), ("hc_post_combine", "hc_pre_mix", "hc_silu_", "broadcast_hc_", "grouped_rms_norm", "row_norm", "rms_norm", "layer_norm", "ple_dilated_conv", "ple_gate_value", "ple_uva_gather", "compact_rows_", "compact_batch_rows_", "bf16_to_f32")),
    ("dense", ("seppia::kernels::dense::", "cublasLt::", "cutlass::"), ("s8tc_gemv_", "s8tc_silu_", "s8tc_gated_mix", "s8tc_swiglu_", "small_gemm_", "gemv_", "w8a8_gemm", "q8_tc_gemm", "dequant_", "quantize_x_q8", "quantize_act_", "quantize_q8", "pad_bf16_n", "ampere_", "splitKreduce", "bf16_row1_dot", "int8_rows", "repack_s8tc", "Kernel2")),
)
_DECODE_START = ("moe_up", "moe_down", "conv1d_recurrent", "gqa_decode")


def classify_kernel(short_name: str, demangled_name: str = "") -> str:
    s, d = short_name or "", demangled_name or ""
    for cat, dem_keys, short_keys in _CAT_RULES:
        if any(k in d for k in dem_keys) or any(k in s for k in short_keys):
            return cat
    return "other"


def _has_table(con: sqlite3.Connection, name: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _cols(con: sqlite3.Connection, name: str) -> set[str]:
    return {r[1] for r in con.execute(f"PRAGMA table_info({name})")}


def detect_window(con: sqlite3.Connection, warmup_gap_ms: float, start_s: float | None, end_s: float | None, middle_pct: float, include_init_prefill: bool) -> dict[str, Any]:
    row = con.execute("SELECT MIN(start), MAX(end), COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    if not row or row[0] is None or row[2] == 0:
        raise ValueError("CUPTI_ACTIVITY_KIND_KERNEL contains no kernel rows")
    t0, t1, total = int(row[0]), int(row[1]), int(row[2])
    gap_ns = int(warmup_gap_ms * 1e6)
    bursts: list[tuple[int, int, int]] = []
    krows = con.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
    bs, be, bc = int(krows[0][0]), int(krows[0][1]), 1
    for s, e in krows[1:]:
        si, ei = int(s), int(e)
        if si > be and (si - be) > gap_ns:
            bursts.append((bs, be, bc))
            bs, be, bc = si, ei, 1
        else:
            be = max(be, ei)
            bc += 1
    bursts.append((bs, be, bc))
    qual = [b for b in bursts if b[2] >= max(1, min(50, total // 10))]
    auto_s, auto_e = (qual[-1] if qual else bursts[-1])[:2]

    trimmed_ms = 0.0
    if start_s is not None:
        w0 = t0 + int(start_s * 1e9)
    else:
        w0 = auto_s
        if not include_init_prefill:
            kcols = _cols(con, "CUPTI_ACTIVITY_KIND_KERNEL")
            preds = (["(k.graphId IS NOT NULL AND k.graphId != 0)"] if "graphId" in kcols else []) + (
                [f"s.value LIKE '%{sub}%'" for sub in _DECODE_START] if "shortName" in kcols else []
            )
            if preds:
                join = "LEFT JOIN StringIds s ON k.shortName = s.id" if "shortName" in kcols else ""
                hit = con.execute(f"SELECT MIN(k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k {join} WHERE k.start>=? AND k.end<=? AND ({' OR '.join(preds)})", (auto_s, auto_e)).fetchone()
                if hit and hit[0] is not None and int(hit[0]) > auto_s:
                    trimmed_ms = (int(hit[0]) - auto_s) / 1e6
                    w0 = int(hit[0])
    w1 = t0 + int(end_s * 1e9) if end_s is not None else auto_e
    if w1 <= w0:
        raise ValueError(f"Empty analysis window: [{(w0 - t0)/1e9:.6f}s .. {(w1 - t0)/1e9:.6f}s]")
    if not (0.0 < middle_pct <= 100.0):
        raise ValueError(f"--middle-pct must be in (0, 100], got {middle_pct}")
    if middle_pct < 100.0:
        margin = int(((100.0 - middle_pct) / 200.0) * (w1 - w0))
        w0, w1 = w0 + margin, w1 - margin
    return {"window_start_ns": w0, "window_end_ns": w1, "window_start_s": round((w0 - t0) / 1e9, 6), "window_end_s": round((w1 - t0) / 1e9, 6), "wall_ms": round((w1 - w0) / 1e6, 3), "burst_count": len(bursts), "middle_pct": middle_pct, "initial_prefill_trimmed_ms": round(trimmed_ms, 3)}


def _load_rules(extra_forbid: list[str], allow_patterns: list[str], rules_json: Path | None) -> tuple[list[tuple[str, re.Pattern[str], str, str]], list[re.Pattern[str]]]:
    raw_rules = list(DEFAULT_RULES)
    allows = [re.compile(p) for p in allow_patterns]
    if rules_json is not None:
        cfg = json.loads(rules_json.read_text(encoding="utf-8"))
        if cfg.get("replace_defaults"):
            raw_rules = []
        raw_rules += [(str(r["name"]), str(r["pattern"]), str(r.get("reason", "custom rule")), str(r.get("kind", "fallback"))) for r in cfg.get("rules", [])]
        allows += [re.compile(str(p)) for p in cfg.get("allow_patterns", [])]
    raw_rules += [(f"cli_forbid_{i}", p, f"matched --forbid-pattern /{p}/", "fallback") for i, p in enumerate(extra_forbid, 1)]
    return [(n, re.compile(p), rs, k) for n, p, rs, k in raw_rules], allows


def _api_match(name: str, base: str) -> bool:
    return name == base or name.startswith(base + "_") or name.startswith(base + "With")


def analyze_sqlite(sqlite_path: Path, *, layers: int = 40, gdn_layers: int = 30, warmup_gap_ms: float = 200.0, window_start_s: float | None = None, window_end_s: float | None = None, middle_pct: float = 100.0, include_initial_prefill: bool = False, idle_gap_us: float = 50.0, expect_pruned_head: bool = False, expect_mega_graph: bool = False, max_graphs_per_round: float | None = None, max_live_graph_inst: int = 0, max_device_sync: int = 0, max_cuda_alloc: int = 0, max_pageable_h2d: int = 0, max_event_sync_ms: float | None = None, max_eager_per_round: float = 25.0, max_decode_prefills: int = 0, min_gpu_busy_pct: float | None = None, max_idle_gap_ms: float | None = None, require_graph: bool = True, extra_forbid: list[str] | None = None, allow_patterns: list[str] | None = None, rules_json: Path | None = None) -> dict[str, Any]:
    if not sqlite_path.is_file():
        raise FileNotFoundError(f"SQLite file not found: {sqlite_path}")
    if layers <= 0 or gdn_layers <= 0:
        raise ValueError("--layers and --gdn-layers must be positive")
    rules, allow_res = _load_rules(extra_forbid or [], allow_patterns or [], rules_json)

    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        if not (_has_table(con, "CUPTI_ACTIVITY_KIND_KERNEL") and _has_table(con, "StringIds")):
            raise ValueError("SQLite missing required nsys tables (CUPTI_ACTIVITY_KIND_KERNEL, StringIds)")
        win = detect_window(con, warmup_gap_ms, window_start_s, window_end_s, middle_pct, include_initial_prefill)
        w0, w1 = win["window_start_ns"], win["window_end_ns"]
        kcols = _cols(con, "CUPTI_ACTIVITY_KIND_KERNEL")
        s_expr, d_expr = ("ss.value" if "shortName" in kcols else "''"), ("sd.value" if "demangledName" in kcols else "''")
        g_expr = "COALESCE(k.graphId, 0)" if "graphId" in kcols else "0"
        joins = ("LEFT JOIN StringIds ss ON k.shortName=ss.id " if "shortName" in kcols else "") + ("LEFT JOIN StringIds sd ON k.demangledName=sd.id" if "demangledName" in kcols else "")
        krows = con.execute(f"SELECT k.start, k.end, {s_expr}, {d_expr}, {g_expr} FROM CUPTI_ACTIVITY_KIND_KERNEL k {joins} WHERE k.start>=? AND k.end<=? ORDER BY k.start", (w0, w1)).fetchall()

        cat_ms, cat_cnt = {c: 0.0 for c in CATEGORIES}, {c: 0 for c in CATEGORIES}
        kagg: dict[str, dict[str, Any]] = {}
        fhits: dict[str, dict[str, Any]] = {}
        merged: list[list[int]] = []
        moe_up_cnt = graph_k = eager_k = total_gpu_ns = 0

        for s_ns, e_ns, s_raw, d_raw, gid in krows:
            si, ei = int(s_ns), int(e_ns)
            dur_ns = max(0, ei - si)
            total_gpu_ns += dur_ns
            dur_ms = dur_ns / 1e6
            if not merged or si > merged[-1][1]:
                merged.append([si, ei])
            elif ei > merged[-1][1]:
                merged[-1][1] = ei
            sn, dn = str(s_raw or ""), str(d_raw or "")
            if not sn and dn:
                sn = dn.split("(", 1)[0].split("::")[-1].strip()
            is_g = bool(gid)
            graph_k += int(is_g)
            eager_k += int(not is_g)
            moe_up_cnt += int("moe_up" in sn)
            cat = classify_kernel(sn, dn)
            cat_ms[cat] += dur_ms
            cat_cnt[cat] += 1
            kr = kagg.setdefault(sn, {"name": sn, "category": cat, "count": 0, "graph_count": 0, "eager_count": 0, "total_ms": 0.0})
            kr["count"] += 1
            kr["graph_count"] += int(is_g)
            kr["eager_count"] += int(not is_g)
            kr["total_ms"] += dur_ms
            comb = f"{sn} {dn}"
            if not any(ar.search(comb) for ar in allow_res):
                for rname, rx, reason, kind in rules:
                    if rx.search(comb):
                        h = fhits.setdefault(rname, {"rule": rname, "kind": kind, "reason": reason, "count": 0, "total_ms": 0.0, "kernels": {}})
                        h["count"] += 1
                        h["total_ms"] += dur_ms
                        h["kernels"][sn] = h["kernels"].get(sn, 0) + 1

        api = {k: 0 for k in ("live_graph_inst", "device_sync", "event_sync", "stream_sync", "graph_launch", "eager_launch", "cuda_alloc")}
        api_ms = {f"{k}_ms": 0.0 for k in api}
        has_rt = _has_table(con, "CUPTI_ACTIVITY_KIND_RUNTIME")
        if has_rt:
            for nm, cnt, ns in con.execute("SELECT s.value, COUNT(*), COALESCE(SUM(r.end-r.start),0) FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id WHERE r.start>=? AND r.start<=? GROUP BY s.value", (w0, w1)):
                n, c, ms = str(nm or ""), int(cnt), float(ns) / 1e6
                for key, bases in (
                    ("live_graph_inst", ("cudaGraphInstantiate",)),
                    ("device_sync", ("cudaDeviceSynchronize",)),
                    ("event_sync", ("cudaEventSynchronize",)),
                    ("stream_sync", ("cudaStreamSynchronize",)),
                    ("graph_launch", ("cudaGraphLaunch",)),
                    ("eager_launch", ("cudaLaunchKernelExC", "cudaLaunchKernel")),
                    ("cuda_alloc", ("cudaMalloc", "cudaFree", "cudaMallocAsync", "cudaFreeAsync", "cudaMallocManaged")),
                ):
                    if any(_api_match(n, b) for b in bases):
                        api[key] += c
                        api_ms[f"{key}_ms"] += ms
                        break

        has_memcpy = _has_table(con, "CUPTI_ACTIVITY_KIND_MEMCPY")
        pageable_h2d_count = 0
        pageable_h2d_bytes = 0
        pageable_h2d_ms = 0.0
        if has_memcpy:
            mcols = _cols(con, "CUPTI_ACTIVITY_KIND_MEMCPY")
            if {"start", "end", "copyKind", "srcKind"} <= mcols:
                htod_kind = 1
                pageable_kind = 0
                if _has_table(con, "ENUM_CUDA_MEMCPY_OPER"):
                    hit = con.execute("SELECT id FROM ENUM_CUDA_MEMCPY_OPER WHERE name='CUDA_MEMCPY_KIND_HTOD'").fetchone()
                    if hit is not None:
                        htod_kind = int(hit[0])
                if _has_table(con, "ENUM_CUDA_MEM_KIND"):
                    hit = con.execute("SELECT id FROM ENUM_CUDA_MEM_KIND WHERE name='CUDA_MEMOPR_MEMORY_KIND_PAGEABLE'").fetchone()
                    if hit is not None:
                        pageable_kind = int(hit[0])
                b_expr = "COALESCE(SUM(bytes), 0)" if "bytes" in mcols else "0"
                row = con.execute(
                    f"SELECT COUNT(*), {b_expr}, COALESCE(SUM(end - start), 0) "
                    "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND start<=? AND copyKind=? AND srcKind=?",
                    (w0, w1, htod_kind, pageable_kind),
                ).fetchone()
                if row is not None:
                    pageable_h2d_count = int(row[0] or 0)
                    pageable_h2d_bytes = int(row[1] or 0)
                    pageable_h2d_ms = float(row[2] or 0) / 1e6
    finally:
        con.close()

    wall_ms, gpu_sum_ms = (w1 - w0) / 1e6, total_gpu_ns / 1e6
    busy_ns = sum(e - s for s, e in merged)
    gpu_busy_pct = (100.0 * busy_ns / (w1 - w0)) if w1 > w0 else 0.0
    gaps_us = [(merged[i][0] - merged[i - 1][1]) / 1e3 for i in range(1, len(merged)) if merged[i][0] > merged[i - 1][1]]
    big_gaps = [g for g in gaps_us if g > idle_gap_us]
    idle_max_ms = (max(big_gaps) / 1e3) if big_gaps else 0.0
    rounds = (moe_up_cnt / float(layers)) if moe_up_cnt > 0 else float(api["graph_launch"])
    denom = rounds if rounds > 0.0 else 1.0
    eager_per_rnd = api["eager_launch"] / denom
    graphs_per_rnd = api["graph_launch"] / denom

    gdn_pf, moe_pf = fhits.get("decode_prefill_gdn", {}).get("count", 0), fhits.get("decode_prefill_moe", {}).get("count", 0)
    storms = math.ceil(gdn_pf / float(gdn_layers)) if gdn_pf else (math.ceil(moe_pf / float(2 * layers)) if moe_pf else 0)

    cats = {c: {"total_ms": round(cat_ms[c], 4), "ms_per_round": round(cat_ms[c] / denom, 4), "pct_gpu": round(100.0 * cat_ms[c] / gpu_sum_ms, 2) if gpu_sum_ms else 0.0, "count": cat_cnt[c]} for c in CATEGORIES}
    top_k = sorted(kagg.values(), key=lambda x: -x["total_ms"])[:10]
    for tk in top_k:
        tk["total_ms"], tk["ms_per_round"], tk["pct_gpu"] = round(tk["total_ms"], 4), round(tk["total_ms"] / denom, 4), round(100.0 * tk["total_ms"] / gpu_sum_ms, 2) if gpu_sum_ms else 0.0
    flist = sorted(fhits.values(), key=lambda x: -x["total_ms"])
    for h in flist:
        h["total_ms"] = round(h["total_ms"], 4)

    viols: list[dict[str, str]] = []
    if api["live_graph_inst"] > max_live_graph_inst:
        viols.append({"gate": "live_graph_inst", "detail": f"live cudaGraphInstantiate*={api['live_graph_inst']} ({api_ms['live_graph_inst_ms']:.2f} ms) > max {max_live_graph_inst}"})
    if api["device_sync"] > max_device_sync:
        viols.append({"gate": "device_sync", "detail": f"cudaDeviceSynchronize={api['device_sync']} ({api_ms['device_sync_ms']:.2f} ms) > max {max_device_sync}"})
    if api["cuda_alloc"] > max_cuda_alloc:
        viols.append({"gate": "cuda_alloc", "detail": f"cudaMalloc/cudaFree={api['cuda_alloc']} ({api_ms['cuda_alloc_ms']:.2f} ms) > max {max_cuda_alloc}"})
    if has_memcpy and pageable_h2d_count > max_pageable_h2d:
        viols.append({"gate": "pageable_h2d", "detail": f"pageable H2D memcpy={pageable_h2d_count} ({pageable_h2d_bytes} B, {pageable_h2d_ms:.2f} ms) > max {max_pageable_h2d}"})
    if max_event_sync_ms is not None and api_ms["event_sync_ms"] > max_event_sync_ms:
        viols.append({"gate": "event_sync_ms", "detail": f"cudaEventSynchronize={api_ms['event_sync_ms']:.2f} ms > max {max_event_sync_ms:.2f} ms"})
    if has_rt and (require_graph or expect_mega_graph) and krows and api["graph_launch"] == 0:
        viols.append({"gate": "graph_inactive", "detail": f"cudaGraphLaunch=0 in decode window ({api['eager_launch']} eager launches)"})
    eff_max_graphs_per_round = max_graphs_per_round if max_graphs_per_round is not None else (1.25 if expect_mega_graph else None)
    if has_rt and eff_max_graphs_per_round is not None and rounds > 0.0 and graphs_per_rnd > eff_max_graphs_per_round:
        viols.append({"gate": "mega_graph_break", "detail": f"cudaGraphLaunch/round={graphs_per_rnd:.2f} ({api['graph_launch']} / {rounds:.1f} rnds) > max {eff_max_graphs_per_round:.2f} (fused Mega-Graph broke into multi-graph)"})
    eff_max_eager = min(max_eager_per_round, 2.0) if expect_mega_graph else max_eager_per_round
    if has_rt and eager_per_rnd > eff_max_eager:
        viols.append({"gate": "eager_per_round", "detail": f"eager_launches/round={eager_per_rnd:.1f} ({api['eager_launch']} / {rounds:.1f} rnds) > max {eff_max_eager:.1f}"})
    if min_gpu_busy_pct is not None and gpu_busy_pct < min_gpu_busy_pct:
        viols.append({"gate": "gpu_busy_pct", "detail": f"gpu_busy={gpu_busy_pct:.1f}% < min {min_gpu_busy_pct:.1f}%"})
    if max_idle_gap_ms is not None and idle_max_ms > max_idle_gap_ms:
        viols.append({"gate": "max_idle_gap_ms", "detail": f"max idle gap={idle_max_ms:.3f} ms > max {max_idle_gap_ms:.3f} ms"})
    if storms > max_decode_prefills:
        viols.append({"gate": "decode_prefills", "detail": f"mid-decode re-prefill storms={storms} (prefill_scan_wy={gdn_pf}, wgemm_q8={moe_pf}) > max {max_decode_prefills}"})
    for h in flist:
        if (h["kind"] == "pruned_head" and not expect_pruned_head) or (h["kind"] == "decode_prefill" and storms <= max_decode_prefills):
            continue
        top_names = ", ".join(f"{k}={v}" for k, v in sorted(h["kernels"].items(), key=lambda kv: -kv[1])[:3])
        viols.append({"gate": f"forbidden:{h['rule']}", "detail": f"{h['rule']}: {h['count']} launches ({h['total_ms']:.2f} ms) — {h['reason']} [{top_names}]"})

    api_out = {**api, **{k: round(v, 3) for k, v in api_ms.items()}, "has_runtime_table": has_rt, "has_memcpy_table": has_memcpy, "pageable_h2d_count": pageable_h2d_count, "pageable_h2d_bytes": pageable_h2d_bytes, "pageable_h2d_ms": round(pageable_h2d_ms, 3)}
    return {"sqlite": str(sqlite_path), "window": win, "layers": layers, "gdn_layers": gdn_layers, "rounds": round(rounds, 3), "moe_up_launches": moe_up_cnt, "total_kernels": len(krows), "graph_kernels": graph_k, "eager_kernels": eager_k, "wall_ms_per_round": round(wall_ms / denom, 4), "gpu_ms_per_round": round(gpu_sum_ms / denom, 4), "gpu_sum_ms": round(gpu_sum_ms, 3), "gpu_busy_ms": round(busy_ns / 1e6, 3), "gpu_busy_pct": round(gpu_busy_pct, 2), "idle_gap_threshold_us": idle_gap_us, "idle_gaps_over_threshold": len(big_gaps), "idle_gaps_total_ms": round(sum(big_gaps) / 1e3, 3), "idle_gap_max_ms": round(idle_max_ms, 3), "graphs_per_round": round(graphs_per_rnd, 2), "eager_launches_per_round": round(eager_per_rnd, 2), "eager_kernels_per_round": round(eager_k / denom, 2), "decode_prefill_storms": storms, "api": api_out, "categories": cats, "top_kernels": top_k, "forbidden": flist, "violations": viols, "passed": len(viols) == 0}


def compare_baseline(current: dict[str, Any], baseline: dict[str, Any], *, max_regress_pct: float = 3.0, min_regress_ms: float = 0.02) -> dict[str, Any]:
    rows, regs = [], []
    pairs = [("TOTAL_WALL", baseline.get("wall_ms_per_round", 0.0), current.get("wall_ms_per_round", 0.0)), ("TOTAL_GPU", baseline.get("gpu_ms_per_round", 0.0), current.get("gpu_ms_per_round", 0.0))] + [
        (c, baseline.get("categories", {}).get(c, {}).get("ms_per_round", 0.0), current.get("categories", {}).get(c, {}).get("ms_per_round", 0.0)) for c in CATEGORIES
    ]
    for name, b_raw, c_raw in pairs:
        b, c = float(b_raw), float(c_raw)
        d = c - b
        pct = (100.0 * d / b) if b > 0.0 else (float("inf") if c > 0.0 else 0.0)
        reg = d > min_regress_ms and pct > max_regress_pct
        st = "REGRESS" if reg else ("IMPROVE" if d < -min_regress_ms and pct < -max_regress_pct else "OK")
        row = {"name": name, "baseline_ms": round(b, 4), "current_ms": round(c, 4), "delta_ms": round(d, 4), "delta_pct": None if math.isinf(pct) else round(pct, 2), "status": st}
        rows.append(row)
        if reg:
            regs.append(row)
    return {"max_regress_pct": max_regress_pct, "min_regress_ms": min_regress_ms, "rows": rows, "regressions": regs, "passed": len(regs) == 0}


def format_report(r: dict[str, Any], diff: dict[str, Any] | None = None) -> str:
    w, a = r["window"], r["api"]
    out = [
        f"=== nsys Budget Gate: {Path(r['sqlite']).name} ===",
        f"Window     : [{w['window_start_s']:.3f}s .. {w['window_end_s']:.3f}s] wall={w['wall_ms']:.2f} ms (middle={w['middle_pct']:.0f}%, init_prefill_trimmed={w['initial_prefill_trimmed_ms']:.2f} ms)",
        f"Rounds     : {r['rounds']:.1f} (moe_up={r['moe_up_launches']}/{r['layers']}) | wall={r['wall_ms_per_round']:.3f} ms/rnd | gpu_sum={r['gpu_ms_per_round']:.3f} ms/rnd",
        f"GPU Busy   : {r['gpu_busy_pct']:.1f}% ({r['gpu_busy_ms']:.2f}/{w['wall_ms']:.2f} ms) | gaps>{r['idle_gap_threshold_us']:.0f}us: {r['idle_gaps_over_threshold']} (sum={r['idle_gaps_total_ms']:.2f} ms, max={r['idle_gap_max_ms']:.2f} ms)",
        f"CUDA API   : graph={a['graph_launch']} ({r['graphs_per_round']:.2f}/rnd, {a['graph_launch_ms']:.2f} ms) | eager={a['eager_launch']} ({r['eager_launches_per_round']:.1f}/rnd; eager_k={r['eager_kernels']}) | inst={a['live_graph_inst']} | alloc={a['cuda_alloc']} | pageable_h2d={a['pageable_h2d_count']} | dev_sync={a['device_sync']} | ev_sync={a['event_sync']} ({a['event_sync_ms']:.2f} ms) | storms={r['decode_prefill_storms']}",
        "\nPer-Category Budget:\n  Category       Total ms     ms/rnd    GPU %    Calls",
    ] + [f"  {c:<12} {r['categories'][c]['total_ms']:10.2f} {r['categories'][c]['ms_per_round']:10.3f} {r['categories'][c]['pct_gpu']:7.2f}% {r['categories'][c]['count']:8d}" for c in CATEGORIES]
    out.append("\nTop-10 Kernels:\n  Kernel                                                 Cat         ms/rnd   GPU%   Calls  Eager")
    out += [f"  {tk['name'][:54]:<54} {tk['category']:<9} {tk['ms_per_round']:8.3f} {tk['pct_gpu']:5.1f}% {tk['count']:7d} {tk['eager_count']:6d}" for tk in r["top_kernels"]]
    if diff is not None:
        out.append(f"\nBaseline Diff (max_regress={diff['max_regress_pct']:.1f}%):\n  Metric         Baseline    Current   Δ ms/rnd       Δ %  Status")
        for x in diff["rows"]:
            pct_s = "   +inf%" if x["delta_pct"] is None else f"{x['delta_pct']:+8.2f}%"
            out.append(f"  {x['name']:<12} {x['baseline_ms']:10.3f} {x['current_ms']:10.3f} {x['delta_ms']:+10.3f} {pct_s}  {x['status']}")
    out.append("\nHYGIENE & FORBIDDEN: PASS" if not r["violations"] else "\nVIOLATIONS:\n" + "\n".join(f"  FAIL [{v['gate']}] {v['detail']}" for v in r["violations"]))
    if diff is not None:
        out.append("BASELINE REGRESSION: PASS" if diff["passed"] else f"BASELINE REGRESSION: FAIL ({len(diff['regressions'])} regressed)")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Seppia nsys SQLite budget & forbidden-kernel gate")
    ap.add_argument("--sqlite", required=True)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--gdn-layers", type=int, default=30)
    ap.add_argument("--warmup-gap-ms", type=float, default=200.0)
    ap.add_argument("--window-start-s", type=float, default=None)
    ap.add_argument("--window-end-s", type=float, default=None)
    ap.add_argument("--middle-pct", type=float, default=100.0)
    ap.add_argument("--include-initial-prefill", action="store_true")
    ap.add_argument("--idle-gap-us", type=float, default=50.0)
    ap.add_argument("--expect-pruned-head", action="store_true")
    ap.add_argument("--expect-mega-graph", action="store_true")
    ap.add_argument("--max-graphs-per-round", type=float, default=None)
    ap.add_argument("--max-live-graph-inst", type=int, default=0)
    ap.add_argument("--max-device-sync", type=int, default=0)
    ap.add_argument("--max-cuda-alloc", type=int, default=0)
    ap.add_argument("--max-pageable-h2d", type=int, default=0)
    ap.add_argument("--max-event-sync-ms", type=float, default=None)
    ap.add_argument("--max-eager-per-round", type=float, default=25.0)
    ap.add_argument("--max-decode-prefills", type=int, default=0)
    ap.add_argument("--min-gpu-busy-pct", type=float, default=None)
    ap.add_argument("--max-idle-gap-ms", type=float, default=None)
    ap.add_argument("--no-require-graph", action="store_true")
    ap.add_argument("--forbid-pattern", action="append", default=[])
    ap.add_argument("--allow-pattern", action="append", default=[])
    ap.add_argument("--rules-json", default=None)
    ap.add_argument("--save-baseline", default=None)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--max-regress-pct", type=float, default=3.0)
    ap.add_argument("--min-regress-ms", type=float, default=0.02)
    ap.add_argument("--json", default=None)
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(argv)
    try:
        rep = analyze_sqlite(Path(a.sqlite), layers=a.layers, gdn_layers=a.gdn_layers, warmup_gap_ms=a.warmup_gap_ms, window_start_s=a.window_start_s, window_end_s=a.window_end_s, middle_pct=a.middle_pct, include_initial_prefill=a.include_initial_prefill, idle_gap_us=a.idle_gap_us, expect_pruned_head=a.expect_pruned_head, expect_mega_graph=a.expect_mega_graph, max_graphs_per_round=a.max_graphs_per_round, max_live_graph_inst=a.max_live_graph_inst, max_device_sync=a.max_device_sync, max_cuda_alloc=a.max_cuda_alloc, max_pageable_h2d=a.max_pageable_h2d, max_event_sync_ms=a.max_event_sync_ms, max_eager_per_round=a.max_eager_per_round, max_decode_prefills=a.max_decode_prefills, min_gpu_busy_pct=a.min_gpu_busy_pct, max_idle_gap_ms=a.max_idle_gap_ms, require_graph=not a.no_require_graph, extra_forbid=a.forbid_pattern, allow_patterns=a.allow_pattern, rules_json=Path(a.rules_json) if a.rules_json else None)
    except (FileNotFoundError, ValueError, sqlite3.Error, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    diff = None
    if a.baseline:
        try:
            diff = compare_baseline(rep, json.loads(Path(a.baseline).read_text(encoding="utf-8")), max_regress_pct=a.max_regress_pct, min_regress_ms=a.min_regress_ms)
            rep["baseline_diff"] = diff
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error reading baseline {a.baseline}: {exc}", file=sys.stderr)
            return 2
    for out_p in (a.save_baseline, a.json):
        if out_p:
            p = Path(out_p)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(format_report(rep, diff))
    return 1 if ((a.strict and not rep["passed"]) or (diff is not None and not diff["passed"])) else 0


if __name__ == "__main__":
    raise SystemExit(main())
