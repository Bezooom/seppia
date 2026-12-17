#!/usr/bin/env python3
"""Self-tests for scripts/check_serve_identity.py using an in-process mock HTTP server."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_serve_identity as csi  # noqa: E402


class MockState:
    def __init__(self, mode: str = "clean") -> None:
        self.mode = mode
        self.lock = threading.Lock()
        self.in_flight = 0
        self.saw_concurrent = False
        self.prompt_calls: dict[str, int] = {}
        self.post_batch_hit = False


def _start_mock(mode: str = "clean") -> tuple[ThreadingHTTPServer, str, MockState]:
    state = MockState(mode)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": "mock-qwen4"}]})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            prompt = str(req["messages"][0]["content"])
            digest = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:12]

            with state.lock:
                state.in_flight += 1
                concurrent = state.in_flight > 1
                if concurrent:
                    state.saw_concurrent = True
                call_num = state.prompt_calls.get(digest, 0) + 1
                state.prompt_calls[digest] = call_num
                after_batch = state.saw_concurrent and not concurrent
                if after_batch:
                    state.post_batch_hit = True
            try:
                if state.mode in ("clean", "batch_drift", "post_batch_crash") and not after_batch:
                    time.sleep(0.015)
                    with state.lock:
                        if state.in_flight > 1:
                            concurrent = True
                            state.saw_concurrent = True
                if state.mode == "long_fail" and len(prompt) > 2000:
                    self._send_json(500, {"error": "invalid_logits on long prefill"})
                    return
                if state.mode == "post_batch_crash" and after_batch:
                    self._send_json(500, {"error": "cudaErrorIllegalAddress"})
                    return

                text = f"reply:{digest}:tokens={req.get('max_tokens')}"
                if state.mode == "repeat_drift" and call_num == 2:
                    text += ":DRIFT"
                elif state.mode == "batch_drift" and concurrent:
                    text += ":BATCH_CORRUPT"
                elif state.mode == "alt_mode":
                    text += ":ALT_DRAFTER"

                self._send_json(
                    200,
                    {
                        "id": "cmpl-mock",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": max(4, len(prompt) // 4), "completion_tokens": 16},
                    },
                )
            finally:
                with state.lock:
                    state.in_flight -= 1

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{port}", state


def test_clean_pass_and_save_compare_ref() -> None:
    srv, url, state = _start_mock("clean")
    try:
        with tempfile.TemporaryDirectory(prefix="serve_id_ok_") as td:
            ref_path = Path(td) / "ref.json"
            out_path = Path(td) / "out.json"
            rc = csi.main(["--url", url, "--concurrency", "4", "--save-ref", str(ref_path)])
            assert rc == 0 and ref_path.is_file()
            assert state.post_batch_hit, "expected post-batch solo request after concurrent burst"
            rc2 = csi.main(["--url", url, "--concurrency", "4", "--compare-ref", str(ref_path), "--json", str(out_path)])
            assert rc2 == 0
            data = json.loads(out_path.read_text(encoding="utf-8"))
            assert data["model"] == "mock-qwen4"
            assert all(v == "PASS" for v in data["checks"].values()), data["checks"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_repeat_determinism_failure() -> None:
    srv, url, _ = _start_mock("repeat_drift")
    try:
        rep = csi.run_identity_suite(url, concurrency=2, run_long_prompt=False)
        assert not rep["passed"] and rep["checks"]["repeat"] == "FAIL"
    finally:
        srv.shutdown()
        srv.server_close()


def test_batch_identity_failure() -> None:
    srv, url, _ = _start_mock("batch_drift")
    try:
        rep = csi.run_identity_suite(url, concurrency=4, run_long_prompt=False)
        assert not rep["passed"] and rep["checks"]["batch"] == "FAIL"
        assert any("BATCH_CORRUPT" in f for f in rep["failures"]), rep["failures"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_batch_solo_lifecycle_failure() -> None:
    srv, url, _ = _start_mock("post_batch_crash")
    try:
        rep = csi.run_identity_suite(url, concurrency=4, run_long_prompt=False)
        assert not rep["passed"] and rep["checks"]["post_batch_solo"] == "FAIL"
    finally:
        srv.shutdown()
        srv.server_close()


def test_long_prompt_failure_and_skip() -> None:
    srv, url, _ = _start_mock("long_fail")
    try:
        assert csi.main(["--url", url, "--concurrency", "2", "--long-prompt"]) == 1
        assert csi.main(["--url", url, "--concurrency", "2", "--no-long-prompt"]) == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_compare_ref_drift_and_empty_ref() -> None:
    srv_ref, url_ref, _ = _start_mock("clean")
    srv_alt, url_alt, _ = _start_mock("alt_mode")
    try:
        with tempfile.TemporaryDirectory(prefix="serve_id_cmp_") as td:
            ref_path = Path(td) / "ref.json"
            empty_ref = Path(td) / "empty.json"
            empty_ref.write_text('{"solo": {}}', encoding="utf-8")
            assert csi.main(["--url", url_ref, "--concurrency", "2", "--save-ref", str(ref_path)]) == 0
            assert csi.main(["--url", url_alt, "--concurrency", "2", "--compare-ref", str(ref_path)]) == 1
            assert csi.main(["--url", url_ref, "--concurrency", "2", "--compare-ref", str(empty_ref)]) == 1
    finally:
        for s in (srv_ref, srv_alt):
            s.shutdown()
            s.server_close()


def main() -> int:
    test_clean_pass_and_save_compare_ref()
    test_repeat_determinism_failure()
    test_batch_identity_failure()
    test_post_batch_solo_lifecycle_failure()
    test_long_prompt_failure_and_skip()
    test_compare_ref_drift_and_empty_ref()
    print("PASS test_check_serve_identity (6/6)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
