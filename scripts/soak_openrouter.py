#!/usr/bin/env python3
import argparse
import asyncio
import json
import os
import random
import signal
import subprocess
import sys
import time
from urllib.parse import urlparse


def read_fd_count(pid: int) -> int:
    try:
        return len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        return -1


def read_rss_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return -1.0


async def one_request(
    host: str, port: int, model: str, api_key: str, kind: int, kill_rate: float, rng: random.Random
) -> tuple[bool, int]:
    auth = f"Authorization: Bearer {api_key}\r\n" if api_key else ""
    if kind == 0:
        path = "/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "soak chat"}],
            "max_tokens": 12,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    elif kind == 1:
        path = "/v1/completions"
        payload = {"model": model, "prompt": "soak legacy", "max_tokens": 8, "stream": False}
    elif kind == 2:
        path = "/v1/messages"
        payload = {
            "model": model,
            "max_tokens": 12,
            "system": [{"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": "soak anthropic"}],
            "stream": True,
        }
    elif kind == 3:
        path = "/v1/responses"
        payload = {"model": model, "input": "soak responses", "stream": False}
    else:
        path = "/metrics"
        payload = None

    reader, writer = await asyncio.open_connection(host, port)
    try:
        if payload is None:
            raw = f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\n{auth}Connection: close\r\n\r\n".encode("ascii")
        else:
            body = json.dumps(payload).encode("utf-8")
            raw = (
                f"POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\n"
                f"Content-Type: application/json\r\n{auth}"
                f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
            ).encode("ascii") + body
        writer.write(raw)
        await writer.drain()
        head = await reader.readuntil(b"\r\n\r\n")
        status = int(head.split(b" ", 2)[1])
        if payload is not None and payload.get("stream") and rng.random() < kill_rate:
            await reader.readline()
            return status in (200, 503), status
        await reader.read()
        return status in (200, 503), status
    except Exception:
        return False, 0
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:
            pass


async def async_main(args: argparse.Namespace) -> int:
    proc = None
    pid = args.pid
    url = args.url
    if args.spawn:
        proc = subprocess.Popen(
            [args.spawn, "--bench-serve", "--port", "0", "--token-delay-ms", "0.5", "--max-queue", "512"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        assert proc.stdout is not None
        ready = proc.stdout.readline().strip()
        if not ready.startswith("READY "):
            proc.terminate()
            raise RuntimeError(f"failed to start soak server: {ready!r}")
        parts = dict(tok.split("=", 1) for tok in ready.split()[1:])
        url = f"http://127.0.0.1:{parts['port']}"
        pid = int(parts["pid"])

    try:
        parsed = urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        rng = random.Random(42)

        # Warm one request before taking baseline FD/RSS snapshot.
        await one_request(host, port, args.model, args.api_key, 4, 0.0, rng)
        fd_before = read_fd_count(pid) if pid > 0 else -1
        rss_before = read_rss_mib(pid) if pid > 0 else -1.0

        ok = 0
        fail = 0
        end_at = time.perf_counter() + args.duration_s

        async def worker(wid: int) -> None:
            nonlocal ok, fail
            local_rng = random.Random(1000 + wid)
            while time.perf_counter() < end_at:
                kind = local_rng.randint(0, 4)
                good, _ = await one_request(
                    host, port, args.model, args.api_key, kind, args.kill_rate, local_rng
                )
                if good:
                    ok += 1
                else:
                    fail += 1

        await asyncio.gather(*(worker(i) for i in range(args.concurrency)))
        await asyncio.sleep(0.15)
        fd_after = read_fd_count(pid) if pid > 0 else -1
        rss_after = read_rss_mib(pid) if pid > 0 else -1.0
        fd_leak = max(0, fd_after - fd_before) if (fd_before >= 0 and fd_after >= 0) else 0

        summary = {
            "duration_s": args.duration_s,
            "concurrency": args.concurrency,
            "kill_rate": args.kill_rate,
            "ok_requests": ok,
            "failed_requests": fail,
            "fd_before": fd_before if fd_before >= 0 else None,
            "fd_after": fd_after if fd_after >= 0 else None,
            "fd_leak": fd_leak,
            "rss_before_mib": round(rss_before, 2) if rss_before >= 0 else None,
            "rss_after_mib": round(rss_after, 2) if rss_after >= 0 else None,
        }
        print(json.dumps(summary, indent=2))
        if fail > 0 or fd_leak > args.max_fd_leak:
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
    ap = argparse.ArgumentParser(description="Mixed-protocol OpenRouter soak test.")
    ap.add_argument("--url", default="http://127.0.0.1:8003")
    ap.add_argument("--model", default="seppia-bench")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--duration-s", type=float, default=5.0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--kill-rate", type=float, default=0.15)
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--max-fd-leak", type=int, default=0)
    ap.add_argument("--spawn", default="")
    return asyncio.run(async_main(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
