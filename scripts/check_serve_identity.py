#!/usr/bin/env python3
"""Serve-level greedy determinism, batch identity (Solo == C=N), lifecycle & long-prompt gate.

Runs pure stdlib HTTP checks against a live `seppia serve` OpenAI `/v1/chat/completions`
endpoint (`temperature=0.0`, `seed=42`, `max_tokens=64`):
  1. Repeat determinism   : prompt 0 twice back-to-back solo -> must match byte-for-byte.
  2. Batch identity       : N distinct prompts solo, then concurrently (C=N) -> every slot == solo.
  3. Post-batch lifecycle : solo prompt 0 immediately after C=N burst -> must not error or drift.
  4. Long-prompt prefill  : ~1,500-token deterministic prompt (`--long-prompt`) -> valid output.
  5. Cross-mode / build   : `--save-ref` / `--compare-ref` exact greedy diff (e.g. spec vs no-spec).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_PROMPTS: tuple[tuple[str, str], ...] = (
    ("code", "Write a concise Python function `fib(n)` returning the n-th Fibonacci number iteratively, with a 1-line docstring."),
    ("json", "Return a compact JSON object with keys `planet`, `moons`, and `rings` for Saturn. No markdown fences."),
    ("prose", "Explain in three short sentences why L2 cache locality matters for GPU matrix-vector multiplication."),
    ("math", "Compute 37 * 43 step by step using the distributive property, then state the final integer."),
)


def make_long_prompt(target_tokens: int = 1500) -> str:
    header = "Below is a numbered hardware telemetry log. Read all entries carefully.\n"
    unit = "Entry {i:04d}: node=gpu{g} temp_c={t} power_w={p} ecc_err=0 clock_mhz=1890 mem_gb=22.4 status=nominal.\n"
    # ~18 tokens per entry -> target_tokens // 18 entries approximates target_tokens
    n_entries = max(10, target_tokens // 18)
    body = "".join(unit.format(i=i, g=i % 4, t=52 + (i % 17), p=240 + (i % 70)) for i in range(1, n_entries + 1))
    footer = f"\nQuestion: What was the total entry count (last entry number) and what was `ecc_err` on Entry {n_entries:04d}? Answer in one sentence."
    return header + body + footer


def _first_diff(a: str, b: str) -> str:
    n = min(len(a), len(b))
    idx = next((i for i in range(n) if a[i] != b[i]), n)
    return f"first diff at char {idx}: ref={a[max(0, idx - 12):idx + 28]!r} vs got={b[max(0, idx - 12):idx + 28]!r}"


def _http_json(url: str, payload: dict[str, Any] | None, api_key: str, timeout_s: float) -> tuple[dict[str, Any], float]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="GET" if payload is None else "POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.perf_counter() - t0
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {raw[:200]}")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        raise RuntimeError(f"HTTP {exc.code}: {body[:200]}") from exc
    except urllib.error.URLError as exc:
        raise ConnectionError(f"request failed ({url}): {exc.reason}") from exc
    obj = json.loads(raw)
    if isinstance(obj, dict) and obj.get("error"):
        raise RuntimeError(f"API error: {obj['error']}")
    return obj, elapsed


def discover_model(base_url: str, api_key: str, timeout_s: float) -> str:
    try:
        obj, _ = _http_json(f"{base_url.rstrip('/')}/v1/models", None, api_key, timeout_s)
        items = obj.get("data") or []
        if items and isinstance(items[0], dict) and items[0].get("id"):
            return str(items[0]["id"])
    except (ConnectionError, RuntimeError, ValueError, KeyError):
        pass
    return "default"


def complete_one(base_url: str, model: str, prompt: str, *, max_tokens: int, seed: int, api_key: str, timeout_s: float) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
    }
    obj, elapsed = _http_json(f"{base_url.rstrip('/')}/v1/chat/completions", payload, api_key, timeout_s)
    choices = obj.get("choices") or []
    if not choices:
        raise RuntimeError(f"missing choices in response: {str(obj)[:200]}")
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    text = f"<think>{reasoning}</think>{content}" if reasoning else content
    finish_reason = str(choices[0].get("finish_reason") or "")
    usage = obj.get("usage") or {}
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    if not text.strip():
        raise RuntimeError(f"empty completion (finish_reason={finish_reason!r}, usage={usage})")
    return {
        "text": text,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "elapsed_s": round(elapsed, 4),
    }


def _check_equal(label: str, ref: dict[str, Any], got: dict[str, Any], failures: list[str]) -> bool:
    if ref["text"] != got["text"]:
        failures.append(f"{label}: text mismatch ({_first_diff(ref['text'], got['text'])})")
        return False
    if ref["finish_reason"] != got["finish_reason"]:
        failures.append(f"{label}: finish_reason mismatch ({ref['finish_reason']!r} vs {got['finish_reason']!r})")
        return False
    return True


def run_identity_suite(
    base_url: str,
    *,
    model: str | None = None,
    prompts: list[tuple[str, str]] | None = None,
    concurrency: int = 4,
    max_tokens: int = 64,
    seed: int = 42,
    api_key: str = "",
    timeout_s: float = 120.0,
    run_long_prompt: bool = True,
    long_prompt_tokens: int = 1500,
    compare_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_model = model or discover_model(base_url, api_key, timeout_s)
    base_prompts = list(prompts or DEFAULT_PROMPTS)
    if concurrency < 1:
        raise ValueError("--concurrency must be >= 1")
    active = [(f"{base_prompts[i % len(base_prompts)][0]}_{i}" if i >= len(base_prompts) else base_prompts[i][0], base_prompts[i % len(base_prompts)][1]) for i in range(concurrency)]

    failures: list[str] = []
    checks: dict[str, str] = {}

    def call(p: str) -> dict[str, Any]:
        return complete_one(base_url, resolved_model, p, max_tokens=max_tokens, seed=seed, api_key=api_key, timeout_s=timeout_s)

    # 1. Solo reference for all N prompts + repeat determinism on prompt 0
    solo: dict[str, dict[str, Any]] = {}
    for name, prompt in active:
        solo[name] = call(prompt)
    repeat_out = call(active[0][1])
    checks["repeat"] = "PASS" if _check_equal(f"repeat[{active[0][0]}]", solo[active[0][0]], repeat_out, failures) else "FAIL"

    # 2. Concurrent C=N batch identity (barrier-aligned burst)
    barrier = threading.Barrier(concurrency)
    batch: dict[str, dict[str, Any]] = {}
    batch_errors: dict[str, str] = {}

    def worker(name: str, prompt: str) -> tuple[str, dict[str, Any] | None, str | None]:
        barrier.wait(timeout=10.0)
        try:
            return name, call(prompt), None
        except Exception as exc:
            return name, None, str(exc)

    t_b0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(worker, name, prompt) for name, prompt in active]
        for fut in futs:
            name, res, err = fut.result()
            if err is not None:
                batch_errors[name] = err
                failures.append(f"batch[{name}]: {err}")
            elif res is not None:
                batch[name] = res
    batch_wall_s = time.perf_counter() - t_b0
    batch_ok = not batch_errors
    for name, _ in active:
        if name in batch:
            batch_ok = _check_equal(f"batch[{name}]", solo[name], batch[name], failures) and batch_ok
    checks["batch"] = "PASS" if batch_ok else "FAIL"
    batch_toks = sum(r["completion_tokens"] for r in batch.values())
    batch_tps = round(batch_toks / batch_wall_s, 2) if batch_wall_s > 0 else 0.0

    # 3. Post-batch Solo lifecycle check (Solo -> C=N -> Solo)
    try:
        post_solo = call(active[0][1])
        checks["post_batch_solo"] = "PASS" if _check_equal(f"post_batch_solo[{active[0][0]}]", solo[active[0][0]], post_solo, failures) else "FAIL"
    except Exception as exc:
        post_solo = {"error": str(exc)}
        failures.append(f"post_batch_solo[{active[0][0]}]: {exc}")
        checks["post_batch_solo"] = "FAIL"

    # 4. Long-prompt prefill check (~1,500 tokens)
    long_out: dict[str, Any] | None = None
    if run_long_prompt:
        try:
            long_out = call(make_long_prompt(long_prompt_tokens))
            checks["long_prompt"] = "PASS"
        except Exception as exc:
            long_out = {"error": str(exc)}
            failures.append(f"long_prompt: {exc}")
            checks["long_prompt"] = "FAIL"

    # 5. Cross-mode / cross-build reference compare
    if compare_ref is not None:
        ref_ok = True
        compared = 0
        ref_solo = compare_ref.get("solo") or {}
        for name, got in solo.items():
            if name in ref_solo:
                compared += 1
                ref_ok = _check_equal(f"compare_ref[solo:{name}]", ref_solo[name], got, failures) and ref_ok
        ref_long = compare_ref.get("long_prompt")
        if long_out and "text" in long_out and isinstance(ref_long, dict) and "text" in ref_long:
            compared += 1
            ref_ok = _check_equal("compare_ref[long_prompt]", ref_long, long_out, failures) and ref_ok
        if compared == 0:
            ref_ok = False
            failures.append("compare_ref: no overlapping prompt keys found in reference JSON")
        checks["compare_ref"] = "PASS" if ref_ok else "FAIL"

    return {
        "url": base_url,
        "model": resolved_model,
        "concurrency": concurrency,
        "max_tokens": max_tokens,
        "seed": seed,
        "batch_wall_s": round(batch_wall_s, 3),
        "batch_completion_tokens": batch_toks,
        "batch_agg_tok_s": batch_tps,
        "checks": checks,
        "solo": solo,
        "repeat": repeat_out,
        "batch": batch,
        "post_batch_solo": post_solo,
        "long_prompt": long_out,
        "failures": failures,
        "passed": len(failures) == 0,
    }


def format_summary(rep: dict[str, Any]) -> str:
    lines = [
        f"=== Serve Identity Gate: {rep['url']} (model={rep['model']}, C={rep['concurrency']}, max_tokens={rep['max_tokens']}) ===",
        f"Batch C={rep['concurrency']}: wall={rep['batch_wall_s']:.2f}s, tokens={rep['batch_completion_tokens']}, agg={rep['batch_agg_tok_s']:.1f} tok/s",
    ]
    for name, status in rep["checks"].items():
        lines.append(f"  [{status}] {name}")
    if rep["failures"]:
        lines.append("FAILURES:")
        lines += [f"  - {f}" for f in rep["failures"]]
    else:
        lines.append("SERVE IDENTITY GATE: PASS")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Seppia serve greedy determinism & C=N batch identity gate")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Base URL of running seppia serve")
    ap.add_argument("--model", default=None, help="Model ID (auto-discovered via /v1/models if omitted)")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key")
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent batch size C (default: 4)")
    ap.add_argument("--max-tokens", type=int, default=64, help="Greedy max_tokens per request (default: 64)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    ap.add_argument("--timeout-s", type=float, default=120.0, help="Per-request HTTP timeout seconds (default: 120)")
    ap.add_argument("--long-prompt", action=argparse.BooleanOptionalAction, default=True, help="Run ~1,500-token prefill check (default: on)")
    ap.add_argument("--long-prompt-tokens", type=int, default=1500, help="Approximate token length for --long-prompt (default: 1500)")
    ap.add_argument("--prompts-json", default=None, help="Optional JSON list of {name, prompt} overrides")
    ap.add_argument("--save-ref", default=None, help="Save greedy outputs JSON for cross-mode/cross-build compare")
    ap.add_argument("--compare-ref", default=None, help="Compare greedy outputs against a saved reference JSON")
    ap.add_argument("--json", default=None, help="Write full JSON receipt to path")
    a = ap.parse_args(argv)

    prompts = None
    compare_ref = None
    try:
        if a.prompts_json:
            raw = json.loads(Path(a.prompts_json).read_text(encoding="utf-8"))
            prompts = [(str(x["name"]), str(x["prompt"])) for x in raw]
        if a.compare_ref:
            compare_ref = json.loads(Path(a.compare_ref).read_text(encoding="utf-8"))
        rep = run_identity_suite(
            a.url,
            model=a.model,
            prompts=prompts,
            concurrency=a.concurrency,
            max_tokens=a.max_tokens,
            seed=a.seed,
            api_key=a.api_key,
            timeout_s=a.timeout_s,
            run_long_prompt=a.long_prompt,
            long_prompt_tokens=a.long_prompt_tokens,
            compare_ref=compare_ref,
        )
    except (ConnectionError, OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    for out_p in (a.save_ref, a.json):
        if out_p:
            p = Path(out_p)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print(format_summary(rep))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
