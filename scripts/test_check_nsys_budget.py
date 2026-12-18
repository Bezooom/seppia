#!/usr/bin/env python3
"""Self-tests for scripts/check_nsys_budget.py; zero GPU or external trace files required."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_nsys_budget as cnb  # noqa: E402


def _make_nsys_db(
    path: Path,
    kernels: list[tuple[int, int, str, str, int]],
    runtimes: list[tuple[int, int, str]],
    memcpys: list[tuple[int, int, int, int, int]] | None = None,
) -> Path:
    con = sqlite3.connect(str(path))
    con.executescript(
        """
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
            start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER, graphId INTEGER
        );
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (
            start INTEGER, end INTEGER, nameId INTEGER
        );
        CREATE TABLE ENUM_CUDA_MEMCPY_OPER (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
        CREATE TABLE ENUM_CUDA_MEM_KIND (id INTEGER PRIMARY KEY, name TEXT, label TEXT);
        INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1, 'CUDA_MEMCPY_KIND_HTOD', 'Host-to-Device'), (2, 'CUDA_MEMCPY_KIND_DTOH', 'Device-to-Host'), (8, 'CUDA_MEMCPY_KIND_DTOD', 'Device-to-Device');
        INSERT INTO ENUM_CUDA_MEM_KIND VALUES (0, 'CUDA_MEMOPR_MEMORY_KIND_PAGEABLE', 'Pageable'), (1, 'CUDA_MEMOPR_MEMORY_KIND_PINNED', 'Pinned'), (2, 'CUDA_MEMOPR_MEMORY_KIND_DEVICE', 'Device');
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (
            start INTEGER, end INTEGER, bytes INTEGER, copyKind INTEGER, srcKind INTEGER
        );
        """
    )
    str_map: dict[str, int] = {}

    def sid(val: str) -> int:
        if val not in str_map:
            idx = len(str_map) + 1
            str_map[val] = idx
            con.execute("INSERT INTO StringIds (id, value) VALUES (?, ?)", (idx, val))
        return str_map[val]

    for s, e, sn, dn, gid in kernels:
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?)",
            (s, e, sid(sn), sid(dn), gid),
        )
    for s, e, api in runtimes:
        con.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?)", (s, e, sid(api)))
    for s, e, nbytes, ckind, skind in memcpys or []:
        con.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, ?)",
            (s, e, nbytes, ckind, skind),
        )
    con.commit()
    con.close()
    return path


def _build_clean_trace(
    path: Path,
    *,
    rounds: int = 4,
    layers: int = 4,
    moe_up_us: int = 500,
    extra_decode_kernels: list[tuple[str, str, int, int]] | None = None,
    extra_decode_apis: list[tuple[str, int]] | None = None,
    extra_decode_memcpys: list[tuple[int, int, int]] | None = None,
    include_init_prefill: bool = True,
) -> Path:
    kernels: list[tuple[int, int, str, str, int]] = []
    runtimes: list[tuple[int, int, str]] = []
    t = 1_000_000_000  # 1.0s

    # Warmup burst before a 300ms gap
    kernels.append((t, t + 100_000, "repack_s8tc_kernel", "seppia::kernels::dense::repack_s8tc_kernel", 0))
    runtimes.append((t, t + 50_000, "cudaGraphInstantiate_v12000"))
    t += 300_100_000  # >200ms warmup gap

    # Legitimate initial prompt prefill right before decode begins
    if include_init_prefill:
        for sn, dn in (
            ("prefill_chunk32_kernel", "seppia::kernels::gdn::prefill_chunk32_kernel"),
            ("wgemm_q8_kernel", "seppia::kernels::moe::wgemm_q8_kernel"),
            ("dequant_s8tc_bf16_kernel", "seppia::kernels::dense::dequant_s8tc_bf16_kernel"),
            ("Kernel2", "void cutlass::Kernel2<cutlass_80_bf16>()"),
        ):
            kernels.append((t, t + 500_000, sn, dn, 0))
            runtimes.append((t, t + 10_000, "cudaLaunchKernel_v7000"))
            t += 500_000

    # Clean graphed decode rounds
    for _ in range(rounds):
        runtimes.append((t, t + 50_000, "cudaGraphLaunch_v10000"))
        for _ in range(layers):
            for sn, dn, us in (
                ("moe_up_s8tc_persistent_kernel", "seppia::kernels::moe::moe_up_s8tc_persistent_kernel", moe_up_us),
                ("moe_down_s8tc_persistent_kernel", "seppia::kernels::moe::moe_down_s8tc_persistent_kernel", 250),
                ("conv1d_recurrent_deferred_norm_gated_128_tree_kernel", "seppia::kernels::gdn::conv1d_recurrent_deferred_norm_gated_128_tree_kernel", 200),
                ("s8tc_gemv_16r_sk_kernel", "seppia::kernels::dense::s8tc_gemv_16r_sk_kernel", 300),
                ("hc_post_combine_vec8_kernel", "seppia::models::qwen4::hc_post_combine_vec8_kernel", 80),
                ("gqa_decode_tc_coop_kernel", "seppia::kernels::attn::gqa_decode_tc_coop_kernel", 100),
            ):
                kernels.append((t, t + us * 1000, sn, dn, 1))
                t += us * 1000
        kernels.append((t, t + 150_000, "pruned_head_kernel", "seppia::kernels::head::pruned::pruned_head_kernel", 1))
        t += 150_000
        kernels.append((t, t + 120_000, "q4_topk_mma_kernel", "seppia::dflash2::kernels::q4_topk_mma_kernel", 1))
        t += 120_000
        # Small 80us gap between rounds to test gap accounting
        t += 80_000

    for sn, dn, us, gid in extra_decode_kernels or []:
        kernels.append((t, t + us * 1000, sn, dn, gid))
        t += us * 1000
    for api, us in extra_decode_apis or []:
        runtimes.append((t - 500_000, t - 500_000 + us * 1000, api))

    memcpys: list[tuple[int, int, int, int, int]] = []
    for nbytes, ckind, skind in extra_decode_memcpys or []:
        memcpys.append((t - 400_000, t - 390_000, nbytes, ckind, skind))

    return _make_nsys_db(path, kernels, runtimes, memcpys)


def test_clean_pass_with_warmup_and_initial_prefill_trimmed() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_clean_") as td:
        db = _build_clean_trace(Path(td) / "clean.sqlite", rounds=5, layers=4)
        rc = cnb.main(["--sqlite", str(db), "--layers", "4", "--expect-pruned-head", "--strict"])
        assert rc == 0, f"clean trace must pass --strict, got rc={rc}"
        rep = cnb.analyze_sqlite(db, layers=4, expect_pruned_head=True)
        assert rep["passed"]
        assert rep["rounds"] == 5.0
        assert rep["window"]["initial_prefill_trimmed_ms"] >= 2.0
        assert rep["categories"]["other"]["total_ms"] == 0.0
        assert rep["categories"]["moe_up"]["ms_per_round"] == 2.0
        assert rep["api"]["live_graph_inst"] == 0
        assert rep["idle_gaps_over_threshold"] >= 4


def test_forbidden_fallback_kernels() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_forbid_") as td:
        db = _build_clean_trace(
            Path(td) / "bad.sqlite",
            rounds=2,
            layers=4,
            extra_decode_kernels=[
                ("pad_bf16_n_kernel", "seppia::kernels::dense::pad_bf16_n_kernel", 100, 0),
                ("dequant_8bit_rows_kernel", "seppia::kernels::dense::dequant_8bit_rows_kernel", 100, 0),
                ("dequant_s8tc_bf16_kernel", "seppia::kernels::dense::dequant_s8tc_bf16_kernel", 100, 0),
                ("Kernel2", "void cutlass::Kernel2<cutlass_80_bf16>()", 100, 0),
                ("ampere_s16816gemm_bf16_64x64", "ampere_s16816gemm_bf16_64x64_tn", 100, 0),
                ("s8tc_q6k_argmax_stage1_kernel", "seppia::kernels::dense::s8tc_q6k_argmax_stage1_kernel", 200, 1),
                ("prefill_scan_wy_kernel", "seppia::kernels::gdn::prefill_scan_wy_kernel", 300, 0),
                ("wgemm_q8_kernel", "seppia::kernels::moe::wgemm_q8_kernel", 400, 0),
            ],
        )
        rep = cnb.analyze_sqlite(db, layers=4, gdn_layers=2, expect_pruned_head=True)
        gates = {v["gate"] for v in rep["violations"]}
        for expected in (
            "forbidden:pad_bf16_n",
            "forbidden:dequant_decode",
            "forbidden:cublaslt_decode",
            "forbidden:unpruned_head",
            "forbidden:decode_prefill_gdn",
            "forbidden:decode_prefill_moe",
            "decode_prefills",
        ):
            assert expected in gates, f"missing expected gate {expected} in {gates}"
        assert rep["decode_prefill_storms"] == 1

        # Without --expect-pruned-head, unpruned_head is not a violation
        rep_no_pruned = cnb.analyze_sqlite(db, layers=4, gdn_layers=2, expect_pruned_head=False)
        assert "forbidden:unpruned_head" not in {v["gate"] for v in rep_no_pruned["violations"]}

        # Custom --forbid-pattern and --allow-pattern
        clean_db = _build_clean_trace(Path(td) / "clean2.sqlite", rounds=2, layers=4)
        assert cnb.main(["--sqlite", str(clean_db), "--layers", "4", "--forbid-pattern", "q4_topk_mma", "--strict"]) == 1
        assert (
            cnb.main(
                [
                    "--sqlite",
                    str(clean_db),
                    "--layers",
                    "4",
                    "--forbid-pattern",
                    "q4_topk_mma",
                    "--allow-pattern",
                    "q4_topk_mma",
                    "--strict",
                ]
            )
            == 0
        )


def test_live_graph_inst_device_sync_and_eager_storm() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_api_") as td:
        apis = [
            ("cudaGraphInstantiate_v12000", 2500),
            ("cudaDeviceSynchronize_v3020", 1200),
            ("cudaEventSynchronize_v3020", 5000),
        ] + [("cudaLaunchKernelExC_v11060", 10)] * 80
        db = _build_clean_trace(Path(td) / "api.sqlite", rounds=2, layers=4, extra_decode_apis=apis)
        rep = cnb.analyze_sqlite(db, layers=4, max_event_sync_ms=2.0, max_eager_per_round=25.0)
        gates = {v["gate"] for v in rep["violations"]}
        assert {"live_graph_inst", "device_sync", "event_sync_ms", "eager_per_round"} <= gates, f"got {gates}"
        assert cnb.main(["--sqlite", str(db), "--layers", "4", "--strict"]) == 1


def test_baseline_save_and_regression_diff() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_base_") as td:
        base_db = _build_clean_trace(Path(td) / "base.sqlite", rounds=4, layers=4, moe_up_us=500)
        base_json = Path(td) / "baseline.json"
        rc_save = cnb.main(["--sqlite", str(base_db), "--layers", "4", "--save-baseline", str(base_json), "--strict"])
        assert rc_save == 0 and base_json.is_file()

        # Small +1% bump passes 3.0% threshold
        ok_db = _build_clean_trace(Path(td) / "ok.sqlite", rounds=4, layers=4, moe_up_us=505)
        assert cnb.main(["--sqlite", str(ok_db), "--layers", "4", "--baseline", str(base_json), "--max-regress-pct", "3.0"]) == 0

        # +10% moe_up bump fails 3.0% threshold even without --strict
        slow_db = _build_clean_trace(Path(td) / "slow.sqlite", rounds=4, layers=4, moe_up_us=550)
        out_json = Path(td) / "diff.json"
        rc_slow = cnb.main(
            [
                "--sqlite",
                str(slow_db),
                "--layers",
                "4",
                "--baseline",
                str(base_json),
                "--max-regress-pct",
                "3.0",
                "--json",
                str(out_json),
            ]
        )
        assert rc_slow == 1
        data = json.loads(out_json.read_text(encoding="utf-8"))
        reg_names = {r["name"] for r in data["baseline_diff"]["regressions"]}
        assert "moe_up" in reg_names and "TOTAL_GPU" in reg_names, f"expected moe_up+TOTAL_GPU regressions, got {reg_names}"


def test_middle_pct_and_error_handling() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_win_") as td:
        db = _build_clean_trace(Path(td) / "win.sqlite", rounds=6, layers=4)
        full = cnb.analyze_sqlite(db, layers=4, middle_pct=100.0)
        mid = cnb.analyze_sqlite(db, layers=4, middle_pct=50.0)
        assert mid["window"]["wall_ms"] < full["window"]["wall_ms"] * 0.6
        assert cnb.main(["--sqlite", str(Path(td) / "missing.sqlite")]) == 2


def test_mega_graph_break_pageable_h2d_and_cuda_alloc() -> None:
    with tempfile.TemporaryDirectory(prefix="nsys_fastpath_") as td:
        # Clean trace passes --expect-mega-graph with pinned H2D (srcKind=1) and 0 allocs
        clean_db = _build_clean_trace(
            Path(td) / "mega_clean.sqlite",
            rounds=4,
            layers=4,
            extra_decode_memcpys=[(256, 1, 1)],  # HtoD from Pinned (srcKind=1) -> OK
        )
        assert cnb.main(["--sqlite", str(clean_db), "--layers", "4", "--expect-mega-graph", "--strict"]) == 0

        # Broken trace: 2x graph launches/round (Mega-Graph split), pageable H2D (srcKind=0), cudaMalloc/cudaFree
        broken_db = _build_clean_trace(
            Path(td) / "mega_broken.sqlite",
            rounds=4,
            layers=4,
            extra_decode_apis=[
                ("cudaGraphLaunch_v10000", 20),
                ("cudaGraphLaunch_v10000", 20),
                ("cudaGraphLaunch_v10000", 20),
                ("cudaGraphLaunch_v10000", 20),
                ("cudaMalloc_v3020", 300),
                ("cudaFree_v3020", 200),
            ],
            extra_decode_memcpys=[(64, 1, 0), (128, 1, 0)],  # HtoD from Pageable (srcKind=0)
        )
        rep = cnb.analyze_sqlite(broken_db, layers=4, expect_mega_graph=True)
        gates = {v["gate"] for v in rep["violations"]}
        assert {"mega_graph_break", "pageable_h2d", "cuda_alloc"} <= gates, f"got {gates}"
        assert rep["graphs_per_round"] == 2.0
        assert rep["api"]["pageable_h2d_count"] == 2
        assert rep["api"]["pageable_h2d_bytes"] == 192
        assert rep["api"]["cuda_alloc"] == 2
        assert cnb.main(["--sqlite", str(broken_db), "--layers", "4", "--expect-mega-graph", "--strict"]) == 1


def test_wave2a_kernel_classification() -> None:
    assert cnb.classify_kernel("q8_tc_gemm_bf16_kernel") == "dense"
    assert cnb.classify_kernel("small_gemm_q8_0_gated_mix_kernel") == "dense"
    assert cnb.classify_kernel("gqa_prefill_sparse_grouped_u8_i8tc_kernel") == "qsa_attn"
    assert cnb.classify_kernel("moe_up_shared_s8tc_kernel") == "moe_up"
    assert cnb.classify_kernel("moe_down_shared_s8tc_kernel") == "moe_down"
    assert cnb.classify_kernel("mtp_gather_slot_hc_kernel") == "dflash2"
    assert cnb.classify_kernel("mtp_sample_batch_step_tokens_kernel") == "dflash2"


def main() -> int:
    test_clean_pass_with_warmup_and_initial_prefill_trimmed()
    test_forbidden_fallback_kernels()
    test_live_graph_inst_device_sync_and_eager_storm()
    test_baseline_save_and_regression_diff()
    test_middle_pct_and_error_handling()
    test_mega_graph_break_pageable_h2d_and_cuda_alloc()
    test_wave2a_kernel_classification()
    print("PASS test_check_nsys_budget (7/7)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
