#!/usr/bin/env python3
"""Self-tests for tools/resplit_pack.py (build, split, join, verify, failure safety)."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import resplit_pack as rp  # noqa: E402


class ResplitPackTest(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(ROOT / "tools" / "resplit_pack.py"), *args],
            capture_output=True,
            text=True,
        )

    def test_build_split_verify_join_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_resplit_") as td:
            d = Path(td)
            sec_a = d / "a.bin"
            sec_b = d / "b.bin"
            sec_c = d / "c.bin"
            sec_a.write_bytes(b"A" * (64 << 10))
            sec_b.write_bytes(b"B" * (128 << 10))
            sec_c.write_bytes(b"C" * (32 << 10))

            single = d / "model.seppia"
            r = self._run_cli(
                "build",
                str(single),
                "--section",
                f"gguf={sec_a}",
                "--section",
                f"tokenizer/tokenizer.json={sec_b}",
                "--section",
                f"vision/mmproj={sec_c}",
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(single.is_file())
            orig_sha = hashlib.sha256(single.read_bytes()).digest()

            r = self._run_cli("verify", str(single))
            self.assertEqual(r.returncode, 0, r.stderr)

            split_dir = d / "split_copy"
            limit = 4 << 20
            r = self._run_cli(
                "split",
                str(single),
                "--max-part-bytes",
                str(limit),
                "-o",
                str(split_dir),
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            p1 = split_dir / "model-01.seppia"
            p2 = split_dir / "model-02.seppia"
            p3 = split_dir / "model-03.seppia"
            self.assertTrue(p1.is_file() and p2.is_file() and p3.is_file())
            self.assertEqual(hashlib.sha256(single.read_bytes()).digest(), orig_sha)

            r = self._run_cli("verify", str(p1))
            self.assertEqual(r.returncode, 0, r.stderr)

            joined = d / "joined.seppia"
            r = self._run_cli("join", str(p1), "-o", str(joined))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(hashlib.sha256(joined.read_bytes()).digest(), orig_sha)
            self.assertEqual(self._run_cli("verify", str(joined)).returncode, 0)

            tampered = bytearray(p2.read_bytes())
            tampered[-1] ^= 0x01
            p2.write_bytes(tampered)
            r = self._run_cli("verify", str(p1))
            self.assertNotEqual(r.returncode, 0)

    def test_in_place_split_and_failure_safety(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_resplit_ip_") as td:
            d = Path(td)
            f1 = d / "f1.bin"
            f2 = d / "f2.bin"
            f1.write_bytes(b"1" * (16 << 10))
            f2.write_bytes(b"2" * (16 << 10))

            src = d / "pack.basalt"
            rp.cmd_build(src, [f"sec1={f1}", f"sec2={f2}"], 64 << 20, b"BASALTMF")
            orig_bytes = src.read_bytes()

            with mock.patch.object(
                rp, "_verify_split_part_readback", side_effect=ValueError("injected readback fail")
            ):
                with self.assertRaises(ValueError):
                    rp.cmd_split(src, 4 << 20, in_place=True)

            self.assertEqual(src.read_bytes(), orig_bytes)
            self.assertFalse((d / "pack-02.basalt").exists())
            self.assertFalse((d / "pack-02.basalt.tmp").exists())

            parts = rp.cmd_split(src, 4 << 20, in_place=True)
            self.assertEqual(len(parts), 2)
            self.assertTrue((d / "pack-01.basalt").is_file())
            self.assertTrue((d / "pack-02.basalt").is_file())
            hdr, _, _, _ = rp.read_pack_metadata(d / "pack-01.basalt")
            self.assertEqual(hdr.magic, b"BASALTMF")
            rp.verify_pack(d / "pack-01.basalt")

    def test_error_limits_and_windows_replace_order(self) -> None:
        with tempfile.TemporaryDirectory(prefix="seppia_resplit_err_") as td:
            d = Path(td)
            big = d / "big.bin"
            big.write_bytes(b"X" * (3 << 20))
            with self.assertRaisesRegex(ValueError, "exceeds max part size"):
                rp.cmd_build(d / "out.seppia", [f"big={big}"], 4 << 20, b"SEPPIAMF")

            items = [(f"s{i}", 1024) for i in range(100)]
            with self.assertRaisesRegex(ValueError, "maximum part count"):
                rp.plan_part_layout(items, 4 << 20)

            small = d / "small.bin"
            small.write_bytes(b"hello")
            replaced: list[tuple[Path, Path]] = []
            orig_replace = rp.os.replace

            def spy_replace(src_p: Path, dst_p: Path) -> None:
                with open(src_p, "rb"):
                    pass
                replaced.append((Path(src_p), Path(dst_p)))
                orig_replace(src_p, dst_p)

            with mock.patch.object(rp.os, "replace", side_effect=spy_replace):
                rp.cmd_build(d / "ok.seppia", [f"small={small}"], 64 << 20, b"SEPPIAMF")
            self.assertEqual(len(replaced), 1)
            self.assertEqual(replaced[0][1], d / "ok.seppia")


if __name__ == "__main__":
    unittest.main()
