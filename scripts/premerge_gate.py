#!/usr/bin/env python3
"""Single-command pre-merge verification gate for seppia (local contributors, agents, and CI)."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _fmt_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"\n==> {_fmt_cmd(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
    if rc != 0:
        print(f"\nPREMERGE GATE FAILED (exit {rc}): {_fmt_cmd(cmd)}", file=sys.stderr, flush=True)
        raise SystemExit(rc)


def _ctest_cfg_flags(build_dir: Path) -> list[str]:
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file() and re.search(r"^CMAKE_CONFIGURATION_TYPES:[^=]*=\S+", cache.read_text(errors="replace"), re.M):
        return ["-C", "Release"]
    if os.name == "nt" and (build_dir / "Release").is_dir():
        return ["-C", "Release"]
    return []


def _ctest_zero_skip(build_dir: Path, label: str, filt: str | None, repeat: int = 1, hide_gpu: bool = False) -> None:
    cfg = _ctest_cfg_flags(build_dir)
    list_cmd = ["ctest", "--test-dir", str(build_dir), *cfg, "-L", label, "-N"]
    if filt:
        list_cmd += ["-R", filt]
    list_out = subprocess.check_output(list_cmd, cwd=ROOT, text=True)
    m = re.search(r"Total Tests:\s*(\d+)", list_out)
    expected = int(m.group(1)) if m else 0
    if expected <= 0:
        print(f"\nPREMERGE GATE FAILED: 0 tests matched label '{label}' (cmd: {_fmt_cmd(list_cmd)})", file=sys.stderr)
        raise SystemExit(1)

    cmd = ["ctest", "--test-dir", str(build_dir), *cfg, "-L", label, "--no-tests=error", "--output-on-failure"]
    if filt:
        cmd += ["-R", filt]
    if repeat > 1:
        cmd += ["--repeat", f"until-fail:{repeat}"]
    env = os.environ.copy()
    if hide_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        print(f"\n==> CUDA_VISIBLE_DEVICES=\"\" {_fmt_cmd(cmd)}", flush=True)
    else:
        print(f"\n==> {_fmt_cmd(cmd)}", flush=True)

    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    rc = proc.wait()
    log = "".join(lines)
    if rc != 0:
        print(f"\nPREMERGE GATE FAILED (exit {rc}): {_fmt_cmd(cmd)}", file=sys.stderr, flush=True)
        raise SystemExit(rc)

    passed = sum(1 for ln in lines if re.search(r"   Passed\s+\d", ln))
    expected_runs = expected * repeat
    skipped = re.search(r"\*\*\*Skipped|Not Run|did not run", log)
    summary_ok = re.search(rf"100% tests passed(, 0 tests failed)? out of {expected}\b", log)
    if skipped or not summary_ok or passed != expected_runs:
        print(
            f"\nPREMERGE GATE FAILED: expected {expected}/{expected} '{label}' tests passed ({expected_runs} runs) "
            f"with 0 skipped (counted passed={passed}, skipped={bool(skipped)})",
            file=sys.stderr,
        )
        raise SystemExit(1)


def step_lint() -> None:
    py = sys.executable
    _run([py, "scripts/style_scan.py", ".", "--include-tests", "--strict"])
    _run([py, "scripts/perf_lint.py", "--strict"])
    self_tests = [
        "scripts/test_perf_lint.py",
        "scripts/test_style_scan.py",
        "scripts/test_check_spills.py",
        "scripts/test_check_cuda_sanitizers.py",
        "scripts/test_check_nsys_budget.py",
        "scripts/test_check_serve_identity.py",
        "scripts/test_deploy_pack.py",
        "scripts/test_resplit_pack.py",
    ]
    if sys.platform.startswith("linux"):
        self_tests.append("scripts/test_profile_mem.py")
    for self_test in self_tests:
        _run([py, self_test])


def _spills_cmd(build_dir: Path, baseline: str | None) -> list[str]:
    cmd = [sys.executable, "scripts/check_spills.py", str(build_dir), "--strict-hot"]
    if baseline:
        cmd += ["--baseline", baseline]
    return cmd


def step_gpu(build_dir: Path, filt: str | None, baseline: str | None) -> None:
    py = sys.executable
    _run(_spills_cmd(build_dir, baseline))
    cfg = _ctest_cfg_flags(build_dir)
    l0_cmd = ["ctest", "--test-dir", str(build_dir), *cfg, "-L", "l0", "--no-tests=error", "--output-on-failure"]
    if filt:
        l0_cmd += ["-R", filt]
    _run(l0_cmd)
    san_cmd = [py, "scripts/check_cuda_sanitizers.py", "--build", str(build_dir)]
    if filt:
        san_cmd += ["--filter", filt]
    _run(san_cmd)


def has_nvidia_gpu() -> bool:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    return subprocess.run([smi, "-L"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Canonical pre-merge verification gate for seppia")
    ap.add_argument("--mode", choices=("lint", "cpu", "gpu", "auto"), default="auto")
    ap.add_argument("--step", choices=("lint", "ctest-cpu", "ctest-mt", "spills", "ctest-l0", "gpu"), default=None)
    ap.add_argument("--build", default="build", help="CMake build directory (default: build)")
    ap.add_argument("--filter", default=None, help="Optional regex passed to ctest -R / cuda sanitizers")
    ap.add_argument("--baseline", default=None, help="Optional spills ratchet baseline JSON")
    ap.add_argument("--repeat", type=int, default=5, help="Repeat count for ctest-mt (default: 5)")
    args = ap.parse_args(argv)
    build_dir = Path(args.build) if Path(args.build).is_absolute() else (ROOT / args.build)

    if args.step == "lint":
        step_lint()
        return 0
    if args.step == "ctest-cpu":
        _ctest_zero_skip(build_dir, "cpu", args.filter, repeat=1, hide_gpu=True)
        return 0
    if args.step == "ctest-mt":
        _ctest_zero_skip(build_dir, "mt", args.filter, repeat=args.repeat, hide_gpu=True)
        return 0
    if args.step == "spills":
        _run(_spills_cmd(build_dir, args.baseline))
        return 0
    if args.step == "ctest-l0":
        cfg = _ctest_cfg_flags(build_dir)
        cmd = ["ctest", "--test-dir", str(build_dir), *cfg, "-L", "l0", "--no-tests=error", "--output-on-failure"]
        if args.filter:
            cmd += ["-R", args.filter]
        _run(cmd)
        return 0
    if args.step == "gpu":
        step_gpu(build_dir, args.filter, args.baseline)
        return 0

    step_lint()
    if args.mode == "lint":
        print("\nPREMERGE GATE OK (mode=lint)")
        return 0

    _ctest_zero_skip(build_dir, "cpu", args.filter, repeat=1, hide_gpu=True)
    _ctest_zero_skip(build_dir, "mt", args.filter, repeat=args.repeat, hide_gpu=True)
    if args.mode == "cpu":
        print("\nPREMERGE GATE OK (mode=cpu)")
        return 0

    if args.mode == "auto" and not has_nvidia_gpu():
        print("\n=== SKIPPED GPU GATES (no NVIDIA GPU detected via nvidia-smi) ===", flush=True)
        print("PREMERGE GATE OK (mode=auto, cpu-only)")
        return 0

    step_gpu(build_dir, args.filter, args.baseline)
    print(f"\nPREMERGE GATE OK (mode={args.mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
