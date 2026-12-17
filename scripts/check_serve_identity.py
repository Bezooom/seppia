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
    ("json", "Return a compact JSON object with keys `slot`, `planet`, `moons`, and `rings` for Saturn with `slot` set to \"SLOT_TAG_01\". No markdown fences."),
    ("prose", "Explain in three short sentences why L2 cache locality matters for GPU matrix-vector multiplication."),
    ("math", "Compute 37 * 43 step by step using the distributive property, then state the final integer."),
    ("json_mars", "Return a compact JSON object with keys `slot`, `planet`, `color` for Mars with `slot` set to \"SLOT_TAG_04\". No markdown fences."),
    ("math_493", "Compute 17 * 29 carefully and state only the final bold integer (e.g. **123**). Reference id SLOT_TAG_05."),
    ("sql", "Write a single SQL query selecting `user_id` and total `amount` from table `orders` grouped by `user_id` having total > 100. Tag SLOT_TAG_06."),
    ("regex", "Give one compact regex matching IPv4 octets 0-255 and explain it in one sentence. Tag SLOT_TAG_07."),
    ("json_jup", "Return a compact JSON object with keys `slot`, `planet`, `type` for Jupiter with `slot` set to \"SLOT_TAG_08\". No markdown fences."),
    ("math_851", "Compute 23 * 37 step by step and end with the final integer. Tag SLOT_TAG_09."),
    ("bitmath", "What is `(0x5A & 0x3C) | (0x12 << 1)` in decimal and hex? Answer in two lines. Tag SLOT_TAG_10."),
    ("json_ven", "Return a compact JSON object with keys `slot`, `planet`, `hot` (boolean) for Venus with `slot` set to \"SLOT_TAG_11\". No markdown fences."),
    ("math_1189", "Compute 29 * 41 step by step and state the final integer. Tag SLOT_TAG_12."),
    ("logic", "If all P are Q and no Q are R, can any P be R? Answer in one short sentence. Tag SLOT_TAG_13."),
    ("json_nep", "Return a compact JSON object with keys `slot`, `planet`, `order` (integer 8) for Neptune with `slot` set to \"SLOT_TAG_14\". No markdown fences."),
    ("math_1517", "Compute 37 * 41 step by step and state the final integer. Tag SLOT_TAG_15."),
)

SLOT_TAG_RE_PREFIX = "SLOT_TAG_"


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
        "content": content,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "elapsed_s": round(elapsed, 4),
    }


def _extract_slot_tags(text: str) -> set[str]:
    tags: set[str] = set()
    start = 0
    while True:
        idx = text.find(SLOT_TAG_RE_PREFIX, start)
        if idx < 0:
            break
        end = idx + len(SLOT_TAG_RE_PREFIX)
        while end < len(text) and (text[end].isalnum() or text[end] == "_"):
            end += 1
        tags.add(text[idx:end])
        start = end
    return tags


def detect_stutter_corruption(text: str) -> str | None:
    """Detect repeated-token stutters such as '**493**\\n\\n3**\\n\\n3**' or duplicate JSON fragments."""
    n = len(text)
    if n < 12:
        return None
    for span in range(3, min(40, n // 3 + 1)):
        for i in range(0, n - span * 3 + 1):
            chunk = text[i : i + span]
            if not chunk.strip():
                continue
            if text[i + span : i + 2 * span] == chunk and text[i + 2 * span : i + 3 * span] == chunk:
                if len(set(chunk)) > 1:
                    return f"3x repeated fragment {chunk!r} at char {i}"
    return None


def _check_slot_health(
    label: str,
    name: str,
    prompt: str,
    res: dict[str, Any],
    all_tags: set[str],
    failures: list[str],
) -> bool:
    ok = True
    own_tags = _extract_slot_tags(prompt)
    found_tags = _extract_slot_tags(res["text"])
    leaked = sorted((found_tags & all_tags) - own_tags)
    if leaked:
        failures.append(f"{label}: cross-slot tag leak {leaked}")
        ok = False
    stutter = detect_stutter_corruption(res.get("content") or res["text"])
    if stutter is not None:
        failures.append(f"{label}: duplicate-token stutter ({stutter})")
        ok = False
    if name.startswith("json") and res.get("finish_reason") == "stop":
        body = (res.get("content") or res["text"]).strip()
        if body.startswith("{") or body.startswith("["):
            try:
                json.loads(body)
            except json.JSONDecodeError as exc:
                failures.append(f"{label}: invalid JSON ({exc.msg}): {body[:120]!r}")
                ok = False
    return ok


def _check_equal(label: str, ref: dict[str, Any], got: dict[str, Any], failures: list[str]) -> bool:
    if ref["text"] != got["text"]:
        failures.append(f"{label}: text mismatch ({_first_diff(ref['text'], got['text'])})")
        return False
    if ref["finish_reason"] != got["finish_reason"]:
        failures.append(f"{label}: finish_reason mismatch ({ref['finish_reason']!r} vs {got['finish_reason']!r})")
        return False
    return True


def _run_concurrent_wave(
    wave_prompts: list[tuple[str, str]],
    solo: dict[str, dict[str, Any]],
    call: Any,
    label_prefix: str,
    all_tags: set[str],
    failures: list[str],
) -> tuple[bool, dict[str, dict[str, Any]], float, int, float]:
    c = len(wave_prompts)
    barrier = threading.Barrier(c)
    batch: dict[str, dict[str, Any]] = {}
    batch_errors: dict[str, str] = {}

    def worker(name: str, prompt: str) -> tuple[str, dict[str, Any] | None, str | None]:
        barrier.wait(timeout=15.0)
        try:
            return name, call(prompt), None
        except Exception as exc:
            return name, None, str(exc)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        futs = [pool.submit(worker, name, prompt) for name, prompt in wave_prompts]
        for fut in futs:
            name, res, err = fut.result()
            if err is not None:
                batch_errors[name] = err
                failures.append(f"{label_prefix}[{name}]: {err}")
            elif res is not None:
                batch[name] = res
    wall_s = time.perf_counter() - t0
    ok = not batch_errors
    for name, prompt in wave_prompts:
        if name in batch:
            ok = _check_equal(f"{label_prefix}[{name}]", solo[name], batch[name], failures) and ok
            ok = _check_slot_health(f"{label_prefix}[{name}]", name, prompt, batch[name], all_tags, failures) and ok
    toks = sum(r["completion_tokens"] for r in batch.values())
    tps = round(toks / wall_s, 2) if wall_s > 0 else 0.0
    return ok, batch, wall_s, toks, tps


def run_identity_suite(
    base_url: str,
    *,
    model: str | None = None,
    prompts: list[tuple[str, str]] | None = None,
    concurrency: int = 4,
    concurrency_levels: list[int] | None = None,
    max_tokens: int = 64,
    seed: int = 42,
    api_key: str = "",
    timeout_s: float = 120.0,
    run_long_prompt: bool = True,
    long_prompt_tokens: int = 1500,
    prefill_lengths: list[int] | None = None,
    compare_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_model = model or discover_model(base_url, api_key, timeout_s)
    base_prompts = list(prompts or DEFAULT_PROMPTS)
    levels = list(concurrency_levels) if concurrency_levels else [concurrency]
    if not levels or any(c < 1 for c in levels):
        raise ValueError("concurrency levels must be >= 1")
    max_c = max(levels)
    active = [
        (f"{base_prompts[i % len(base_prompts)][0]}_{i}" if i >= len(base_prompts) else base_prompts[i][0], base_prompts[i % len(base_prompts)][1])
        for i in range(max_c)
    ]
    all_tags: set[str] = set()
    for _, prompt in active:
        all_tags |= _extract_slot_tags(prompt)

    failures: list[str] = []
    checks: dict[str, str] = {}

    def call(p: str) -> dict[str, Any]:
        return complete_one(base_url, resolved_model, p, max_tokens=max_tokens, seed=seed, api_key=api_key, timeout_s=timeout_s)

    # 1. Solo reference for all prompts up to max(levels) + repeat determinism on prompt 0
    solo: dict[str, dict[str, Any]] = {}
    for name, prompt in active:
        solo[name] = call(prompt)
    repeat_out = call(active[0][1])
    checks["repeat"] = "PASS" if _check_equal(f"repeat[{active[0][0]}]", solo[active[0][0]], repeat_out, failures) else "FAIL"

    # 2. Concurrent C=N batch identity across all requested concurrency levels (e.g. C=4 & C=16)
    batch_waves: dict[str, dict[str, Any]] = {}
    first_batch: dict[str, dict[str, Any]] = {}
    first_wall_s = 0.0
    first_toks = 0
    first_tps = 0.0
    for idx, c in enumerate(levels):
        wave_prompts = active[:c]
        label = "batch" if len(levels) == 1 else f"batch_c{c}"
        ok, wave_batch, wall_s, toks, tps = _run_concurrent_wave(
            wave_prompts, solo, call, label, all_tags, failures
        )
        checks[label] = "PASS" if ok else "FAIL"
        batch_waves[f"c{c}"] = {
            "concurrency": c,
            "wall_s": round(wall_s, 3),
            "completion_tokens": toks,
            "agg_tok_s": tps,
            "passed": ok,
            "outputs": wave_batch,
        }
        if idx == 0:
            first_batch = wave_batch
            first_wall_s = wall_s
            first_toks = toks
            first_tps = tps
    if len(levels) > 1:
        checks["batch"] = "PASS" if all(w["passed"] for w in batch_waves.values()) else "FAIL"

    # 3. Post-batch Solo lifecycle check (Solo -> C=N... -> Solo)
    try:
        post_solo = call(active[0][1])
        checks["post_batch_solo"] = "PASS" if _check_equal(f"post_batch_solo[{active[0][0]}]", solo[active[0][0]], post_solo, failures) else "FAIL"
    except Exception as exc:
        post_solo = {"error": str(exc)}
        failures.append(f"post_batch_solo[{active[0][0]}]: {exc}")
        checks["post_batch_solo"] = "FAIL"

    # 4. Long-prompt prefill check(s) (e.g. 1500, 8192, 32768)
    long_out: dict[str, Any] | None = None
    long_runs: dict[str, dict[str, Any]] = {}
    if run_long_prompt:
        lengths = list(prefill_lengths) if prefill_lengths else [long_prompt_tokens]
        all_long_ok = True
        for plen in lengths:
            key = "long_prompt" if len(lengths) == 1 else f"long_prompt_{plen}"
            try:
                out = call(make_long_prompt(plen))
                long_runs[str(plen)] = out
                if long_out is None:
                    long_out = out
                checks[key] = "PASS"
            except Exception as exc:
                err_obj = {"error": str(exc)}
                long_runs[str(plen)] = err_obj
                if long_out is None:
                    long_out = err_obj
                failures.append(f"{key}: {exc}")
                checks[key] = "FAIL"
                all_long_ok = False
        if len(lengths) > 1:
            checks["long_prompt"] = "PASS" if all_long_ok else "FAIL"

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
        "concurrency": levels[0],
        "concurrency_levels": levels,
        "max_tokens": max_tokens,
        "seed": seed,
        "batch_wall_s": round(first_wall_s, 3),
        "batch_completion_tokens": first_toks,
        "batch_agg_tok_s": first_tps,
        "batch_waves": batch_waves,
        "checks": checks,
        "solo": solo,
        "repeat": repeat_out,
        "batch": first_batch,
        "post_batch_solo": post_solo,
        "long_prompt": long_out,
        "long_prompts": long_runs,
        "failures": failures,
        "passed": len(failures) == 0,
    }


def format_summary(rep: dict[str, Any]) -> str:
    levels = rep.get("concurrency_levels") or [rep["concurrency"]]
    lines = [
        f"=== Serve Identity Gate: {rep['url']} (model={rep['model']}, C={','.join(str(c) for c in levels)}, max_tokens={rep['max_tokens']}) ===",
    ]
    waves = rep.get("batch_waves") or {}
    if waves:
        for w in waves.values():
            lines.append(
                f"Batch C={w['concurrency']}: wall={w['wall_s']:.2f}s, tokens={w['completion_tokens']}, agg={w['agg_tok_s']:.1f} tok/s"
            )
    else:
        lines.append(
            f"Batch C={rep['concurrency']}: wall={rep['batch_wall_s']:.2f}s, tokens={rep['batch_completion_tokens']}, agg={rep['batch_agg_tok_s']:.1f} tok/s"
        )
    for name, status in rep["checks"].items():
        lines.append(f"  [{status}] {name}")
    if rep["failures"]:
        lines.append("FAILURES:")
        lines += [f"  - {f}" for f in rep["failures"]]
    else:
        lines.append("SERVE IDENTITY GATE: PASS")
    return "\n".join(lines)


def _parse_int_csv(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"invalid positive integer CSV: {raw!r}")
    return vals


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Seppia serve greedy determinism & C=N batch identity gate")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="Base URL of running seppia serve")
    ap.add_argument("--model", default=None, help="Model ID (auto-discovered via /v1/models if omitted)")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key")
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent batch size C (default: 4)")
    ap.add_argument(
        "--concurrency-levels",
        default=None,
        help="Comma-separated concurrent batch sizes to test in one run (e.g. '4,16' for batch_tree ON + OFF)",
    )
    ap.add_argument("--max-tokens", type=int, default=64, help="Greedy max_tokens per request (default: 64)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    ap.add_argument("--timeout-s", type=float, default=120.0, help="Per-request HTTP timeout seconds (default: 120)")
    ap.add_argument("--long-prompt", action=argparse.BooleanOptionalAction, default=True, help="Run long-prompt prefill check(s) (default: on)")
    ap.add_argument("--long-prompt-tokens", type=int, default=1500, help="Approximate token length for --long-prompt (default: 1500)")
    ap.add_argument(
        "--prefill-lengths",
        default=None,
        help="Comma-separated approximate prefill token lengths (e.g. '1500,8192,32768')",
    )
    ap.add_argument("--prompts-json", default=None, help="Optional JSON list of {name, prompt} overrides")
    ap.add_argument("--save-ref", default=None, help="Save greedy outputs JSON for cross-mode/cross-build compare")
    ap.add_argument("--compare-ref", default=None, help="Compare greedy outputs against a saved reference JSON")
    ap.add_argument("--json", default=None, help="Write full JSON receipt to path")
    a = ap.parse_args(argv)

    prompts = None
    compare_ref = None
    try:
        concurrency_levels = _parse_int_csv(a.concurrency_levels) if a.concurrency_levels else None
        prefill_lengths = _parse_int_csv(a.prefill_lengths) if a.prefill_lengths else None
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
            concurrency_levels=concurrency_levels,
            max_tokens=a.max_tokens,
            seed=a.seed,
            api_key=a.api_key,
            timeout_s=a.timeout_s,
            run_long_prompt=a.long_prompt,
            long_prompt_tokens=a.long_prompt_tokens,
            prefill_lengths=prefill_lengths,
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
