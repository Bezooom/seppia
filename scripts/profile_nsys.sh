#!/usr/bin/env bash
# Linux/WSL bash wrapper for Nsight Systems profiling.
set -euo pipefail

usage() {
  echo "Usage: $0 [-o <report_prefix>] [--] <seppia_cmd> [args...]" >&2
}

OUT="seppia_profile"
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|--output)
      if [[ $# -lt 2 ]]; then
        echo "error: -o/--output requires a report prefix argument" >&2
        usage
        exit 2
      fi
      OUT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; break ;;
    *) break ;;
  esac
done

OUT="${OUT%.nsys-rep}"

if [[ $# -eq 0 ]]; then
  usage
  exit 2
fi

NSYS="$(command -v nsys || true)"
if [[ -z "$NSYS" && -x /usr/local/cuda/bin/nsys ]]; then
  NSYS="/usr/local/cuda/bin/nsys"
fi
if [[ -z "$NSYS" ]]; then
  echo "error: nsys not found. Install with: sudo apt install nsight-systems-cli" >&2
  exit 1
fi

echo "==> Capturing Nsight Systems trace to ${OUT}.nsys-rep" >&2
"$NSYS" profile \
  --trace=cuda,nvtx,osrt \
  --cuda-graph-trace=node \
  --cuda-memory-usage=true \
  --force-overwrite=true \
  -o "$OUT" \
  "$@"

echo ""
echo "==> Nsight Systems Summary (top GPU kernels, memory copy stalls, CUDA API, NVTX stage timings)"
"$NSYS" stats \
  --force-export=true \
  --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,nvtx_sum \
  "${OUT}.nsys-rep"

echo ""
echo "==> CUDA Graph & Sync Sanity Check"
if command -v python3 >/dev/null 2>&1; then
  STATS_INPUT="${OUT}.nsys-rep"
  if [[ -f "${OUT}.sqlite" ]]; then
    STATS_INPUT="${OUT}.sqlite"
  fi
  API_ERR_FILE="$(mktemp)"
  trap 'rm -f "$API_ERR_FILE"' EXIT
  if API_CSV="$("$NSYS" stats --format csv --output - --report cuda_api_sum "$STATS_INPUT" 2>"$API_ERR_FILE")"; then
    printf '%s\n' "$API_CSV" | python3 -c '
import csv
import io
import sys

lines = [ln for ln in sys.stdin.read().splitlines() if ln.strip()]
header_idx = next((i for i, ln in enumerate(lines) if "num calls" in ln.lower() and "name" in ln.lower()), None)
if header_idx is None:
    print("  No CUDA API rows captured in cuda_api_sum.")
    sys.exit(0)

reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
fields = reader.fieldnames or []
name_col = next((c for c in fields if c.strip().lower() == "name"), None)
calls_col = next((c for c in fields if c.strip().lower().startswith("num calls")), None)
time_col = next((c for c in fields if c.strip().lower().startswith("total time")), None)
if not name_col or not calls_col:
    print("  Unable to parse cuda_api_sum CSV columns.")
    sys.exit(0)

time_scale_to_ms = 1e-6
if time_col:
    low_t = time_col.lower()
    if "(ms)" in low_t:
        time_scale_to_ms = 1.0
    elif "(us)" in low_t or "(\u00b5s)" in low_t or "(\u03bcs)" in low_t:
        time_scale_to_ms = 1e-3
    elif "(s)" in low_t:
        time_scale_to_ms = 1e3

def parse_int(val: str) -> int:
    try:
        return int((val or "").replace(",", "").strip())
    except ValueError:
        return 0

def parse_float(val: str) -> float:
    try:
        return float((val or "").replace(",", "").strip())
    except ValueError:
        return 0.0

def matches(api_name: str, base: str) -> bool:
    return api_name == base or api_name.startswith(base + "_")

graph_calls = 0
graph_ms = 0.0
eager_kernel_calls = 0
eager_ex_calls = 0
eager_ms = 0.0
sync_rows = {
    "cudaStreamSynchronize": [0, 0.0],
    "cudaDeviceSynchronize": [0, 0.0],
}
other_syncs: list[tuple[str, int, float]] = []

for row in reader:
    name = (row.get(name_col) or "").strip()
    if not name:
        continue
    calls = parse_int(row.get(calls_col, ""))
    ms = parse_float(row.get(time_col, "")) * time_scale_to_ms if time_col else 0.0
    if matches(name, "cudaGraphLaunch"):
        graph_calls += calls
        graph_ms += ms
    elif matches(name, "cudaLaunchKernelExC"):
        eager_ex_calls += calls
        eager_ms += ms
    elif matches(name, "cudaLaunchKernel"):
        eager_kernel_calls += calls
        eager_ms += ms
    elif matches(name, "cudaStreamSynchronize"):
        sync_rows["cudaStreamSynchronize"][0] += calls
        sync_rows["cudaStreamSynchronize"][1] += ms
    elif matches(name, "cudaDeviceSynchronize"):
        sync_rows["cudaDeviceSynchronize"][0] += calls
        sync_rows["cudaDeviceSynchronize"][1] += ms
    elif "Synchronize" in name and calls > 0:
        other_syncs.append((name, calls, ms))

eager_total = eager_kernel_calls + eager_ex_calls
print(f"  cudaGraphLaunch        : {graph_calls:,} calls ({graph_ms:.2f} ms)")
print(
    f"  eager kernel launches  : {eager_total:,} calls ({eager_ms:.2f} ms) "
    f"[cudaLaunchKernel={eager_kernel_calls:,}, cudaLaunchKernelExC={eager_ex_calls:,}]"
)
for sync_name in ("cudaStreamSynchronize", "cudaDeviceSynchronize"):
    sc, sms = sync_rows[sync_name]
    print(f"  {sync_name:<22} : {sc:,} calls ({sms:.2f} ms)")
for sname, sc, sms in sorted(other_syncs, key=lambda x: -x[2])[:3]:
    print(f"  {sname:<22} : {sc:,} calls ({sms:.2f} ms)")

if graph_calls == 0 and eager_total > 0:
    print(f"  FLAG: cudaGraphLaunch=0 while eager kernel launches dominate ({eager_total:,} calls) — CUDA Graph inactive!")
elif graph_calls > 0:
    print(f"  STATUS: CUDA Graph active ({graph_calls:,} graph launches, {eager_total:,} eager launches).")
else:
    print("  STATUS: No CUDA kernel or graph launches recorded.")

dev_sync_calls, dev_sync_ms = sync_rows["cudaDeviceSynchronize"]
if dev_sync_calls > 0:
    print(
        f"  FLAG: cudaDeviceSynchronize called {dev_sync_calls:,} time(s) "
        f"({dev_sync_ms:.2f} ms) — check for full-device stalls!"
    )
'
  else
    rc=$?
    echo "  error: nsys stats cuda_api_sum failed (exit $rc):" >&2
    cat "$API_ERR_FILE" >&2
    exit "$rc"
  fi
else
  echo "  (python3 not found; inspect cuda_api_sum table above)"
fi

echo ""
echo "Trace saved: ${OUT}.nsys-rep (open in Nsight Systems GUI for full timeline)"
