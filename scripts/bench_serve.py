#!/usr/bin/env python3
import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from urllib.parse import urlparse


def read_rss_kib(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return -1


def read_fd_count(pid: int) -> int:
    try:
        return len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        return -1


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


async def http_get_json(host: str, port: int, path: str, api_key: str) -> dict:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        auth = f"Authorization: Bearer {api_key}\r\n" if api_key else ""
        req = f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\n{auth}Connection: close\r\n\r\n"
        writer.write(req.encode("ascii"))
        await writer.drain()
        raw = await reader.read()
    finally:
        writer.close()
        await writer.wait_closed()
    sep = raw.find(b"\r\n\r\n")
    return json.loads(raw[sep + 4 :].decode("utf-8")) if sep >= 0 else {}


async def run_sse_wave(
    host: str, port: int, model: str, api_key: str, concurrency: int, pid: int
) -> dict:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "benchmark stream"}],
            "max_tokens": 16,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    auth = f"Authorization: Bearer {api_key}\r\n" if api_key else ""
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"{auth}"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body

    opened = asyncio.Event()
    open_count = 0
    peak_rss_kib = read_rss_kib(pid) if pid > 0 else -1
    base_rss_kib = peak_rss_kib
    ttft_ms: list[float] = []
    itl_ms: list[float] = []
    ok_streams = 0
    errors = 0

    async def one_stream(idx: int) -> None:
        nonlocal open_count, ok_streams, errors, peak_rss_kib
        try:
            reader, writer = await asyncio.open_connection(host, port)
        except OSError:
            errors += 1
            return
        try:
            t_send = time.perf_counter()
            writer.write(req)
            await writer.drain()
            open_count += 1
            if open_count >= concurrency:
                if pid > 0:
                    peak_rss_kib = max(peak_rss_kib, read_rss_kib(pid))
                opened.set()
            head = await reader.readuntil(b"\r\n\r\n")
            if not head.startswith(b"HTTP/1.1 200"):
                errors += 1
                return
            first_at = None
            prev_at = None
            saw_done = False
            while True:
                line = await reader.readline()
                if not line:
                    break
                if line.startswith(b"data: "):
                    now = time.perf_counter()
                    if first_at is None:
                        first_at = now
                        ttft_ms.append((now - t_send) * 1000.0)
                    elif prev_at is not None:
                        itl_ms.append((now - prev_at) * 1000.0)
                    prev_at = now
                    if b"[DONE]" in line:
                        saw_done = True
            if saw_done:
                ok_streams += 1
            else:
                errors += 1
        except Exception:
            errors += 1
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass

    t0 = time.perf_counter()
    await asyncio.gather(*(one_stream(i) for i in range(concurrency)))
    wall_s = time.perf_counter() - t0
    rss_delta = (peak_rss_kib - base_rss_kib) if (pid > 0 and base_rss_kib > 0) else 0
    return {
        "concurrency": concurrency,
        "ok_streams": ok_streams,
        "errors": errors,
        "wall_s": round(wall_s, 3),
        "ttft_p50_ms": round(pct(ttft_ms, 50), 2),
        "ttft_p95_ms": round(pct(ttft_ms, 95), 2),
        "ttft_p99_ms": round(pct(ttft_ms, 99), 2),
        "itl_p50_ms": round(pct(itl_ms, 50), 2),
        "itl_p95_ms": round(pct(itl_ms, 95), 2),
        "itl_p99_ms": round(pct(itl_ms, 99), 2),
        "peak_rss_kib": peak_rss_kib,
        "kib_per_conn": round(max(0.0, rss_delta / max(1, concurrency)), 2) if pid > 0 else None,
    }


async def run_cancel_bench(
    host: str, port: int, model: str, api_key: str, count: int, pid: int
) -> dict:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "long stream for cancel"}],
            "max_tokens": 64,
            "stream": True,
        }
    ).encode("utf-8")
    auth = f"Authorization: Bearer {api_key}\r\n" if api_key else ""
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"{auth}"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body

    conns = []
    base_rss = read_rss_kib(pid) if pid > 0 else -1
    for _ in range(count):
        r, w = await asyncio.open_connection(host, port)
        w.write(req)
        conns.append((r, w))
    await asyncio.gather(*(w.drain() for _, w in conns))
    await asyncio.sleep(0.05)
    peak_rss = read_rss_kib(pid) if pid > 0 else -1

    t0 = time.perf_counter()
    for _, w in conns:
        w.close()
    await asyncio.gather(*(w.wait_closed() for _, w in conns), return_exceptions=True)

    cancel_ms = 0.0
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        h = await http_get_json(host, port, "/health", api_key)
        if h.get("waiting", 0) == 0 and not h.get("busy", False):
            cancel_ms = (time.perf_counter() - t0) * 1000.0
            break
        await asyncio.sleep(0.002)
    else:
        cancel_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "streams_aborted": count,
        "cancel_drain_ms": round(cancel_ms, 2),
        "open_kib_per_conn": round(max(0.0, (peak_rss - base_rss) / max(1, count)), 2)
        if (pid > 0 and base_rss > 0 and peak_rss > 0)
        else None,
    }


async def async_main(args: argparse.Namespace) -> int:
    proc = None
    pid = args.pid
    url = args.url
    if args.spawn:
        cmd = [
            args.spawn,
            "--bench-serve",
            "--port",
            "0",
            "--token-delay-ms",
            str(args.token_delay_ms),
            "--max-queue",
            "1024",
            "--max-connections",
            "2048",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        if not ready_line.startswith("READY "):
            proc.terminate()
            raise RuntimeError(f"bench server failed to start: {ready_line!r}")
        parts = dict(tok.split("=", 1) for tok in ready_line.split()[1:])
        url = f"http://127.0.0.1:{parts['port']}"
        pid = int(parts["pid"])

    try:
        parsed = urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)

        await http_get_json(host, port, "/livez", args.api_key)
        fd_before = read_fd_count(pid) if pid > 0 else -1

        levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
        waves = []
        for n in levels:
            waves.append(await run_sse_wave(host, port, args.model, args.api_key, n, pid))

        cancel = await run_cancel_bench(host, port, args.model, args.api_key, args.cancel_streams, pid)
        await asyncio.sleep(0.1)
        fd_after = read_fd_count(pid) if pid > 0 else -1
        fd_leak = max(0, fd_after - fd_before) if (fd_before >= 0 and fd_after >= 0) else None

        result = {
            "url": url,
            "model": args.model,
            "waves": waves,
            "cancel": cancel,
            "fd_before": fd_before if fd_before >= 0 else None,
            "fd_after": fd_after if fd_after >= 0 else None,
            "fd_leak": fd_leak,
        }

        print("| Concurrency | OK | Err | Wall (s) | TTFT p50/p95/p99 (ms) | ITL p50/p95/p99 (ms) | KiB/conn |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for w in waves:
            kpc = f"{w['kib_per_conn']:.2f}" if w["kib_per_conn"] is not None else "n/a"
            print(
                f"| {w['concurrency']} | {w['ok_streams']} | {w['errors']} | {w['wall_s']:.3f} "
                f"| {w['ttft_p50_ms']:.2f}/{w['ttft_p95_ms']:.2f}/{w['ttft_p99_ms']:.2f} "
                f"| {w['itl_p50_ms']:.2f}/{w['itl_p95_ms']:.2f}/{w['itl_p99_ms']:.2f} | {kpc} |"
            )
        print(
            f"\nCancel ({cancel['streams_aborted']} mid-stream drops): {cancel['cancel_drain_ms']:.2f} ms"
            f" | Open KiB/conn: {cancel['open_kib_per_conn']} | FD leak: {fd_leak}"
        )
        print("\n" + json.dumps(result, indent=2))
        if any(w["errors"] > 0 for w in waves):
            return 1
        if fd_leak is not None and fd_leak > 0:
            return 1
        return 0
    finally:
        if proc is not None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark OpenAI-compatible async SSE server.")
    ap.add_argument("--url", default="http://127.0.0.1:8003")
    ap.add_argument("--model", default="seppia-bench")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--concurrency", default="64,256,512")
    ap.add_argument("--cancel-streams", type=int, default=64)
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--spawn", default="", help="Path to test_serve_async_sse binary for loopback FakeEngine mode")
    ap.add_argument("--token-delay-ms", type=float, default=0.5)
    return asyncio.run(async_main(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
