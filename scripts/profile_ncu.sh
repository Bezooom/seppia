#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 [-o <report_prefix>] [-k <kernel_regex>] [-n <launch_count>] [-s <launch_skip>] [--] <cmd> [args...]" >&2
}

OUT="ncu_profile"
KERNEL_REGEX=""
LAUNCH_COUNT=10
LAUNCH_SKIP=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--output)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      OUT="$2"; shift 2 ;;
    -k|--kernel)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      KERNEL_REGEX="$2"; shift 2 ;;
    -n|--launch-count)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      LAUNCH_COUNT="$2"; shift 2 ;;
    -s|--launch-skip)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      LAUNCH_SKIP="$2"; shift 2 ;;
    -h|--help)
      usage
      exit 0 ;;
    --)
      shift; break ;;
    -*)
      echo "error: unknown option: $1" >&2
      usage
      exit 2 ;;
    *)
      break ;;
  esac
done

if [[ $# -eq 0 ]]; then
  usage
  exit 2
fi

OUT="${OUT%.ncu-repz}"
OUT="${OUT%.ncu-rep}"

if ! [[ "$LAUNCH_COUNT" =~ ^[0-9]+$ && "$LAUNCH_SKIP" =~ ^[0-9]+$ ]]; then
  echo "error: -n/--launch-count and -s/--launch-skip must be non-negative integers" >&2
  exit 2
fi

NCU="$(command -v ncu || true)"
if [[ -z "$NCU" && -x /usr/local/cuda/bin/ncu ]]; then
  NCU="/usr/local/cuda/bin/ncu"
fi
if [[ -z "$NCU" ]]; then
  echo "error: ncu not found in PATH or /usr/local/cuda/bin/ncu. Install NVIDIA Nsight Compute CLI." >&2
  exit 1
fi

if [[ $(id -u) -ne 0 && -r /proc/driver/nvidia/params ]]; then
  RM_ADMIN="$(awk '/^RmProfilingAdminOnly:/ {print $2}' /proc/driver/nvidia/params)"
  if [[ -n "$RM_ADMIN" && "$RM_ADMIN" != "0" ]]; then
    echo "error: NVIDIA GPU performance counters require root (RmProfilingAdminOnly=${RM_ADMIN})." >&2
    echo "Fix (once, then reboot or reload the nvidia kernel module):" >&2
    echo "  echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-ncu.conf" >&2
    echo "  sudo update-initramfs -u" >&2
    echo "Or rerun this command with sudo." >&2
    exit 1
  fi
fi

METRICS_LIST=(
  "gpu__time_duration.sum"
  "sm__throughput.avg.pct_of_peak_sustained_elapsed"
  "dram__throughput.avg.pct_of_peak_sustained_elapsed"
  "lts__throughput.avg.pct_of_peak_sustained_elapsed"
  "l1tex__throughput.avg.pct_of_peak_sustained_elapsed"
  "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
  "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"
  "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active"
  "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active"
  "sm__warps_active.avg.pct_of_peak_sustained_active"
  "launch__registers_per_thread"
  "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
  "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"
  "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"
  "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct"
  "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct"
  "smsp__warp_issue_stalled_tex_throttle_per_warp_active.pct"
  "smsp__warp_issue_stalled_barrier_per_warp_active.pct"
  "smsp__warp_issue_stalled_wait_per_warp_active.pct"
  "smsp__warp_issue_stalled_not_selected_per_warp_active.pct"
  "smsp__warp_issue_stalled_drain_per_warp_active.pct"
)
METRICS="$(IFS=,; printf '%s' "${METRICS_LIST[*]}")"

NCU_ARGS=(
  --force-overwrite
  -o "$OUT"
  --target-processes all
  --graph-profiling node
  --replay-mode kernel
  --metrics "$METRICS"
)
if [[ -n "$KERNEL_REGEX" ]]; then
  NCU_ARGS+=(--kernel-name-base demangled --kernel-name "regex:${KERNEL_REGEX}")
fi
NCU_ARGS+=(
  --launch-skip "$LAUNCH_SKIP"
  --launch-count "$LAUNCH_COUNT"
)

echo "==> Capturing Nsight Compute report to ${OUT}.ncu-rep[z]" >&2
"$NCU" "${NCU_ARGS[@]}" "$@"

REPORT=""
if [[ -f "${OUT}.ncu-rep" ]]; then
  REPORT="${OUT}.ncu-rep"
elif [[ -f "${OUT}.ncu-repz" ]]; then
  REPORT="${OUT}.ncu-repz"
else
  echo "error: expected report not found: ${OUT}.ncu-rep (or ${OUT}.ncu-repz)" >&2
  exit 1
fi

echo ""
echo "==> Nsight Compute Roofline & Stall Summary (${REPORT})"
"$NCU" --import "${REPORT}" --csv --page raw | python3 -c '
import csv
import io
import re
import sys
from collections import defaultdict

STALL_LABELS = (
    ("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct", "long_sb"),
    ("smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct", "short_sb"),
    ("smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct", "math_pipe"),
    ("smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct", "mio"),
    ("smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct", "lg"),
    ("smsp__warp_issue_stalled_tex_throttle_per_warp_active.pct", "tex"),
    ("smsp__warp_issue_stalled_barrier_per_warp_active.pct", "barrier"),
    ("smsp__warp_issue_stalled_wait_per_warp_active.pct", "wait"),
    ("smsp__warp_issue_stalled_not_selected_per_warp_active.pct", "not_sel"),
    ("smsp__warp_issue_stalled_drain_per_warp_active.pct", "drain"),
)

PCT_METRICS = (
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
    "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
) + tuple(m for m, _ in STALL_LABELS)

TIME_SCALE = {
    "nsecond": 1e-3,
    "ns": 1e-3,
    "usecond": 1.0,
    "us": 1.0,
    "msecond": 1e3,
    "ms": 1e3,
    "second": 1e6,
    "s": 1e6,
}

def parse_num(raw: str) -> float:
    s = (raw or "").strip().replace(",", "")
    if not s or s.lower() in ("n/a", "nan", "inf"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0

def canonical_kernel(name: str) -> str:
    clean = re.sub(r"^void\s+", "", name.strip())
    clean = clean.replace("(anonymous namespace)::", "")
    depth = 0
    for i, ch in enumerate(clean):
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        elif ch == "(" and depth == 0:
            clean = clean[:i]
            break
    return clean.strip()

def display_kernel(clean: str, count: int) -> str:
    head, sep, tail = clean.partition("<")
    disp = head.rsplit("::", 1)[-1] + sep + tail
    if len(disp) > 48:
        disp = disp[:45] + "..."
    return f"{disp} (x{count})" if count > 1 else disp

raw_lines = sys.stdin.read().splitlines()
header_idx = next((i for i, ln in enumerate(raw_lines) if "\"Kernel Name\"" in ln or "Kernel Name," in ln), None)
if header_idx is None:
    print("No profiled kernels found in report.")
    sys.exit(0)

rows = list(csv.reader(io.StringIO("\n".join(raw_lines[header_idx:]))))
if len(rows) < 2:
    print("No profiled kernels found in report.")
    sys.exit(0)

header = rows[0]
col = {name: i for i, name in enumerate(header)}
if "Kernel Name" not in col:
    print("No profiled kernels found in report.")
    sys.exit(0)

k_idx = col["Kernel Name"]
t_idx = col.get("gpu__time_duration.sum")
reg_idx = col.get("launch__registers_per_thread")

data_start = 1
time_scale = 1.0
if len(rows) > 1 and len(rows[1]) > k_idx and not rows[1][k_idx].strip():
    units = rows[1]
    if t_idx is not None and t_idx < len(units):
        time_scale = TIME_SCALE.get(units[t_idx].strip().lower(), 1.0)
    data_start = 2

agg = defaultdict(lambda: {"count": 0, "time_us": 0.0, "regs": 0, "weighted": defaultdict(float)})
for r in rows[data_start:]:
    if len(r) <= k_idx:
        continue
    kname = r[k_idx].strip()
    if not kname:
        continue
    key = canonical_kernel(kname)
    t_us = parse_num(r[t_idx]) * time_scale if (t_idx is not None and t_idx < len(r)) else 0.0
    w = t_us if t_us > 0.0 else 1.0
    st = agg[key]
    st["count"] += 1
    st["time_us"] += t_us
    if reg_idx is not None and reg_idx < len(r):
        st["regs"] = max(st["regs"], int(round(parse_num(r[reg_idx]))))
    for m in PCT_METRICS:
        idx = col.get(m)
        if idx is not None and idx < len(r):
            st["weighted"][m] += parse_num(r[idx]) * w
    st["weighted"]["__w__"] += w

if not agg:
    print("No profiled kernels found in report.")
    sys.exit(0)

headers = [
    "Kernel", "Time(us)", "SM%", "DRAM%", "L2%", "L1%", "TC%", "FMA%", "XU%", "LSU%", "Occ%", "Regs",
    "Top-2 Stalls", "Bottleneck",
]
table = []
for key, st in sorted(agg.items(), key=lambda kv: -kv[1]["time_us"]):
    w_tot = st["weighted"]["__w__"] or 1.0
    avg = lambda m: st["weighted"][m] / w_tot
    sm = avg("sm__throughput.avg.pct_of_peak_sustained_elapsed")
    dram = avg("dram__throughput.avg.pct_of_peak_sustained_elapsed")
    l2 = avg("lts__throughput.avg.pct_of_peak_sustained_elapsed")
    l1 = avg("l1tex__throughput.avg.pct_of_peak_sustained_elapsed")
    tc = avg("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active")
    fma = avg("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active")
    xu = avg("sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active")
    lsu = avg("sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active")
    occ = avg("sm__warps_active.avg.pct_of_peak_sustained_active")

    stalls = sorted(((avg(m), lbl) for m, lbl in STALL_LABELS), key=lambda x: -x[0])
    top2 = ", ".join(f"{lbl}:{val:.1f}%" for val, lbl in stalls[:2] if val > 0.0) or "-"

    mem_peak = max(dram, l2, l1, lsu)
    comp_peak = max(sm, tc, fma, xu)
    if mem_peak >= 60.0 and mem_peak >= comp_peak:
        bottleneck = "MEM-BOUND"
    elif comp_peak >= 60.0:
        bottleneck = "COMPUTE-BOUND"
    else:
        bottleneck = "STALL-BOUND"

    cnt = st["count"]
    label = display_kernel(key, cnt)
    mean_us = st["time_us"] / cnt
    table.append([
        label, f"{mean_us:.1f}", f"{sm:.1f}", f"{dram:.1f}", f"{l2:.1f}", f"{l1:.1f}",
        f"{tc:.1f}", f"{fma:.1f}", f"{xu:.1f}", f"{lsu:.1f}", f"{occ:.1f}", str(st["regs"]),
        top2, bottleneck,
    ])

widths = [max(len(headers[c]), max(len(row[c]) for row in table)) for c in range(len(headers))]
def fmt_row(row):
    parts = []
    for c, cell in enumerate(row):
        parts.append(cell.ljust(widths[c]) if c in (0, 12, 13) else cell.rjust(widths[c]))
    return " | ".join(parts)

print(fmt_row(headers))
print("-|-".join("-" * w for w in widths))
for row in table:
    print(fmt_row(row))
'
echo ""
echo "Report saved: ${REPORT} (open in Nsight Compute GUI for full roofline & source stalls)"
