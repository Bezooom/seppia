#!/usr/bin/env python3
"""Canonical offline Pack v3 builder, splitter, joiner, and verifier (Basalt v0.8.0 wire-compatible)."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

HEADER_BYTES = 64 << 10
SECTION_ALIGN_BYTES = 2 << 20
VERSION_V3 = 3
VERSION_V2 = 2
MAX_PARTS = 99
MAX_SECTIONS = 511
CHUNK_BYTES = 16 << 20

FILE_HEADER_FMT = "<8sIIQBB6s32s"
SECTION_ENTRY_FMT = "<64sQQ32sB15s"
PART_ENTRY_FMT = "<Q32s"

FILE_HEADER_SIZE = struct.calcsize(FILE_HEADER_FMT)
SECTION_ENTRY_SIZE = struct.calcsize(SECTION_ENTRY_FMT)
PART_ENTRY_SIZE = struct.calcsize(PART_ENTRY_FMT)

VALID_MAGICS = (b"SEPPIAMF", b"BASALTMF")


@dataclass
class SectionMeta:
    name: str
    part: int
    offset: int
    size: int
    sha256: bytes


@dataclass
class HeaderMeta:
    magic: bytes
    version: int
    n_sections: int
    file_bytes: int
    part: int
    extra_parts: int
    pack_id: bytes


def align_up(value: int, align: int) -> int:
    return (value + align - 1) & ~(align - 1)


def validate_section_name(name: str) -> bytes:
    raw = name.encode("utf-8")
    if not raw or len(raw) > 64:
        raise ValueError(f"section name must be 1..64 UTF-8 bytes: {name!r}")
    if name.startswith("/") or name.endswith("/") or ".." in name or "\\" in name:
        raise ValueError(f"invalid section name: {name!r}")
    for b in raw:
        if b < 0x20 or b == 0x7F:
            raise ValueError(f"non-printable character in section name: {name!r}")
    return raw


def compute_canonical_pack_id(sections: list[SectionMeta]) -> bytes:
    h = hashlib.sha256()
    for sec in sections:
        h.update(sec.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(struct.pack("<BQQ", sec.part, sec.offset, sec.size))
        h.update(sec.sha256)
    return h.digest()


def pack_file_header(
    magic: bytes,
    version: int,
    n_sections: int,
    file_bytes: int,
    part: int,
    extra_parts: int,
    pack_id: bytes,
) -> bytes:
    if magic not in VALID_MAGICS:
        raise ValueError(f"unsupported magic: {magic!r}")
    if len(pack_id) != 32:
        raise ValueError("pack_id must be 32 bytes")
    return struct.pack(
        FILE_HEADER_FMT,
        magic,
        version,
        n_sections,
        file_bytes,
        part,
        extra_parts,
        b"\x00" * 6,
        pack_id,
    )


def pack_section_entry(sec: SectionMeta) -> bytes:
    raw_name = validate_section_name(sec.name)
    padded = raw_name + b"\x00" * (64 - len(raw_name))
    return struct.pack(
        SECTION_ENTRY_FMT,
        padded,
        sec.offset,
        sec.size,
        sec.sha256,
        sec.part,
        b"\x00" * 15,
    )


def build_header_block(
    magic: bytes,
    version: int,
    file_bytes: int,
    part: int,
    extra_parts: int,
    pack_id: bytes,
    sections: list[SectionMeta],
    part_sizes: list[int] | None = None,
) -> bytes:
    entries_bytes = len(sections) * SECTION_ENTRY_SIZE
    parts_bytes = (len(part_sizes) * PART_ENTRY_SIZE) if part_sizes else 0
    if FILE_HEADER_SIZE + entries_bytes + parts_bytes > HEADER_BYTES:
        raise ValueError("section and part tables exceed 64 KiB header")
    buf = bytearray(HEADER_BYTES)
    buf[0:FILE_HEADER_SIZE] = pack_file_header(
        magic, version, len(sections), file_bytes, part, extra_parts, pack_id
    )
    pos = FILE_HEADER_SIZE
    for sec in sections:
        buf[pos : pos + SECTION_ENTRY_SIZE] = pack_section_entry(sec)
        pos += SECTION_ENTRY_SIZE
    if part_sizes:
        for sz in part_sizes:
            buf[pos : pos + PART_ENTRY_SIZE] = struct.pack(PART_ENTRY_FMT, sz, pack_id)
            pos += PART_ENTRY_SIZE
    return bytes(buf)


def parse_header_bytes(raw: bytes, path: Path) -> HeaderMeta:
    if len(raw) < HEADER_BYTES:
        raise ValueError(f"{path.name}: truncated (shorter than 64 KiB header)")
    magic, version, n_sections, file_bytes, part, extra_parts, reserved, pack_id = struct.unpack(
        FILE_HEADER_FMT, raw[0:FILE_HEADER_SIZE]
    )
    if magic not in VALID_MAGICS:
        raise ValueError(f"{path.name}: invalid pack magic")
    if reserved != b"\x00" * 6:
        raise ValueError(f"{path.name}: non-zero header reserved bytes")
    if not ((version == VERSION_V3) or (version == VERSION_V2 and extra_parts == 0)):
        raise ValueError(f"{path.name}: unsupported version {version} with extra_parts={extra_parts}")
    if extra_parts + 1 > MAX_PARTS:
        raise ValueError(f"{path.name}: part count exceeds {MAX_PARTS}")
    return HeaderMeta(magic, version, n_sections, file_bytes, part, extra_parts, pack_id)


def parse_section_bytes(raw: bytes, path: Path, total_parts: int) -> SectionMeta:
    name_raw, offset, size, sha, part, reserved = struct.unpack(SECTION_ENTRY_FMT, raw)
    if reserved != b"\x00" * 15:
        raise ValueError(f"{path.name}: non-zero section reserved bytes")
    nul = name_raw.find(b"\x00")
    if nul >= 0:
        if any(b != 0 for b in name_raw[nul:]):
            raise ValueError(f"{path.name}: non-NUL trailing bytes in section name")
        name_bytes = name_raw[:nul]
    else:
        name_bytes = name_raw
    name = name_bytes.decode("utf-8")
    validate_section_name(name)
    if part >= total_parts:
        raise ValueError(f"{path.name}: section {name!r} part {part} out of range")
    if offset < HEADER_BYTES or (offset % SECTION_ALIGN_BYTES) != 0:
        raise ValueError(f"{path.name}: section {name!r} unaligned offset {offset}")
    return SectionMeta(name=name, part=part, offset=offset, size=size, sha256=sha)


def sibling_part_path(part1_path: Path, part_1based: int) -> Path:
    stem = part1_path.stem
    if not stem.endswith("-01") or len(stem) < 4:
        raise ValueError(f"{part1_path.name}: multi-part part 1 stem must end with '-01'")
    return part1_path.with_name(f"{stem[:-3]}-{part_1based:02d}{part1_path.suffix}")


def multipart_base_path(single_path: Path) -> Path:
    stem = single_path.stem
    if re.search(r"-\d\d$", stem):
        stem = stem[:-3]
    return single_path.with_name(f"{stem}-01{single_path.suffix}")


def hash_file_range(path: Path, offset: int, size: int) -> bytes:
    h = hashlib.sha256()
    rem = size
    with path.open("rb") as f:
        f.seek(offset)
        while rem > 0:
            chunk = f.read(min(CHUNK_BYTES, rem))
            if not chunk:
                raise ValueError(f"{path.name}: unexpected EOF while hashing")
            h.update(chunk)
            rem -= len(chunk)
    return h.digest()


def copy_range_and_hash(src_f, src_offset: int, dst_f, dst_offset: int, size: int) -> bytes:
    h = hashlib.sha256()
    src_f.seek(src_offset)
    dst_f.seek(dst_offset)
    rem = size
    while rem > 0:
        chunk = src_f.read(min(CHUNK_BYTES, rem))
        if not chunk:
            raise ValueError("unexpected EOF while copying section")
        dst_f.write(chunk)
        h.update(chunk)
        rem -= len(chunk)
    return h.digest()


def read_pack_metadata(part1_path: Path) -> tuple[HeaderMeta, list[SectionMeta], list[Path], list[int]]:
    actual_p1 = part1_path.stat().st_size
    if actual_p1 < HEADER_BYTES:
        raise ValueError(f"{part1_path.name}: truncated (shorter than 64 KiB header)")
    with part1_path.open("rb") as f:
        raw_hdr = f.read(HEADER_BYTES)
    hdr = parse_header_bytes(raw_hdr, part1_path)
    if hdr.part != 0:
        raise ValueError(f"{part1_path.name}: not part 1 (got part {hdr.part + 1}); pass part 1 instead")
    if actual_p1 != hdr.file_bytes:
        raise ValueError(f"{part1_path.name}: size mismatch (expected {hdr.file_bytes}, got {actual_p1})")
    if hdr.n_sections == 0 or hdr.n_sections > MAX_SECTIONS:
        raise ValueError(f"{part1_path.name}: invalid section count {hdr.n_sections}")
    if (
        FILE_HEADER_SIZE + hdr.n_sections * SECTION_ENTRY_SIZE + hdr.extra_parts * PART_ENTRY_SIZE
        > HEADER_BYTES
    ):
        raise ValueError(f"{part1_path.name}: header tables overflow 64 KiB")

    total_parts = hdr.extra_parts + 1
    sections: list[SectionMeta] = []
    seen_names: set[str] = set()
    for i in range(hdr.n_sections):
        off = FILE_HEADER_SIZE + i * SECTION_ENTRY_SIZE
        sec = parse_section_bytes(raw_hdr[off : off + SECTION_ENTRY_SIZE], part1_path, total_parts)
        if sec.name in seen_names:
            raise ValueError(f"{part1_path.name}: duplicate section {sec.name!r}")
        seen_names.add(sec.name)
        sections.append(sec)

    canonical_id = compute_canonical_pack_id(sections)
    if hdr.extra_parts == 0:
        if hdr.pack_id != b"\x00" * 32 and hdr.pack_id != canonical_id:
            raise ValueError(f"{part1_path.name}: invalid single-file pack_id")
    else:
        if hdr.pack_id == b"\x00" * 32 or hdr.pack_id != canonical_id:
            raise ValueError(f"{part1_path.name}: multi-part pack_id mismatch")

    part_paths = [part1_path]
    part_sizes = [hdr.file_bytes]
    part_tbl_off = FILE_HEADER_SIZE + hdr.n_sections * SECTION_ENTRY_SIZE
    for j in range(hdr.extra_parts):
        poff = part_tbl_off + j * PART_ENTRY_SIZE
        p_bytes, p_id = struct.unpack(PART_ENTRY_FMT, raw_hdr[poff : poff + PART_ENTRY_SIZE])
        if p_id != hdr.pack_id:
            raise ValueError(f"{part1_path.name}: part entry {j + 2} pack_id mismatch")
        pp = sibling_part_path(part1_path, j + 2)
        if not pp.is_file():
            raise ValueError(f"{pp.name}: missing part {j + 2} of {total_parts}")
        actual_sz = pp.stat().st_size
        if actual_sz < HEADER_BYTES:
            raise ValueError(f"{pp.name}: truncated")
        with pp.open("rb") as pf:
            p_raw = pf.read(HEADER_BYTES)
        ph = parse_header_bytes(p_raw, pp)
        if (
            ph.magic != hdr.magic
            or ph.version != VERSION_V3
            or ph.part != j + 1
            or ph.extra_parts != hdr.extra_parts
            or ph.pack_id != hdr.pack_id
            or ph.file_bytes != p_bytes
        ):
            raise ValueError(f"{pp.name}: not this pack")
        if actual_sz != p_bytes:
            raise ValueError(f"{pp.name}: size mismatch (expected {p_bytes}, got {actual_sz})")
        part_paths.append(pp)
        part_sizes.append(p_bytes)

    ranges_by_part: list[list[tuple[int, int]]] = [[] for _ in range(total_parts)]
    for sec in sections:
        if sec.offset + sec.size > part_sizes[sec.part]:
            raise ValueError(f"{part1_path.name}: section {sec.name!r} exceeds part size")
        if sec.size > 0:
            ranges_by_part[sec.part].append((sec.offset, sec.offset + sec.size))
    for p_idx, ranges in enumerate(ranges_by_part):
        ranges.sort()
        for k in range(1, len(ranges)):
            if ranges[k][0] < ranges[k - 1][1]:
                raise ValueError(f"{part1_path.name}: overlapping sections in part {p_idx + 1}")

    return hdr, sections, part_paths, part_sizes


def verify_pack(part1_path: Path) -> None:
    _, sections, part_paths, _ = read_pack_metadata(part1_path)
    for sec in sections:
        digest = hash_file_range(part_paths[sec.part], sec.offset, sec.size)
        if digest != sec.sha256:
            raise ValueError(
                f"{part_paths[sec.part].name}: SHA-256 mismatch for section {sec.name!r}"
            )


def plan_part_layout(
    items: list[tuple[str, int]], max_part_bytes: int
) -> tuple[list[tuple[int, int]], list[int]]:
    if max_part_bytes < SECTION_ALIGN_BYTES:
        raise ValueError("max_part_bytes must be at least 2 MiB")
    placements: list[tuple[int, int]] = []
    part_cursors: list[int] = [HEADER_BYTES]
    for name, size in items:
        cur_part = len(part_cursors) - 1
        off = align_up(part_cursors[cur_part], SECTION_ALIGN_BYTES)
        if off + size > max_part_bytes:
            if part_cursors[cur_part] == HEADER_BYTES:
                raise ValueError(
                    f"section {name!r} ({size} bytes) exceeds max part size ({max_part_bytes} bytes)"
                )
            cur_part += 1
            if cur_part >= MAX_PARTS:
                raise ValueError(f"pack exceeds maximum part count ({MAX_PARTS})")
            part_cursors.append(HEADER_BYTES)
            off = align_up(HEADER_BYTES, SECTION_ALIGN_BYTES)
            if off + size > max_part_bytes:
                raise ValueError(
                    f"section {name!r} ({size} bytes) exceeds max part size ({max_part_bytes} bytes)"
                )
        placements.append((cur_part, off))
        part_cursors[cur_part] = off + size
    return placements, part_cursors


def _atomic_commit_file(tmp_path: Path, final_path: Path) -> None:
    os.replace(tmp_path, final_path)


def _write_temp_part(
    tmp_path: Path,
    file_bytes: int,
    copy_ops: list[tuple[Path, int, int, int]],
    header_block: bytes,
) -> None:
    with tmp_path.open("wb") as dst_f:
        dst_f.write(header_block)
        for src_path, src_off, dst_off, size in copy_ops:
            with src_path.open("rb") as src_f:
                copy_range_and_hash(src_f, src_off, dst_f, dst_off, size)
        dst_f.seek(0, os.SEEK_END)
        cur_sz = dst_f.tell()
        if cur_sz < file_bytes:
            dst_f.seek(file_bytes - 1)
            dst_f.write(b"\x00")
        dst_f.flush()
        os.fsync(dst_f.fileno())


def cmd_build(
    out_path: Path,
    section_args: list[str],
    max_part_bytes: int,
    magic: bytes,
) -> list[Path]:
    if not section_args:
        raise ValueError("build requires at least one --section name=path")
    inputs: list[tuple[str, Path, int]] = []
    seen: set[str] = set()
    for spec in section_args:
        if "=" not in spec:
            raise ValueError(f"invalid --section {spec!r}; expected name=path")
        name, raw_p = spec.split("=", 1)
        validate_section_name(name)
        if name in seen:
            raise ValueError(f"duplicate section name: {name!r}")
        seen.add(name)
        src_p = Path(raw_p)
        if not src_p.is_file():
            raise ValueError(f"section input does not exist: {src_p}")
        inputs.append((name, src_p, src_p.stat().st_size))

    if len(inputs) > MAX_SECTIONS:
        raise ValueError(f"too many sections ({len(inputs)} > {MAX_SECTIONS})")

    placements, part_sizes = plan_part_layout([(n, sz) for n, _, sz in inputs], max_part_bytes)
    total_parts = len(part_sizes)
    extra_parts = total_parts - 1

    sections: list[SectionMeta] = []
    for (name, src_p, sz), (part_idx, off) in zip(inputs, placements):
        sha = hash_file_range(src_p, 0, sz)
        sections.append(SectionMeta(name=name, part=part_idx, offset=off, size=sz, sha256=sha))

    pack_id = b"\x00" * 32 if extra_parts == 0 else compute_canonical_pack_id(sections)

    if extra_parts == 0:
        final_paths = [out_path]
    else:
        p1 = out_path if out_path.stem.endswith("-01") else multipart_base_path(out_path)
        final_paths = [p1] + [sibling_part_path(p1, p + 1) for p in range(1, total_parts)]

    tmp_paths: list[Path] = []
    try:
        for p_idx in range(total_parts):
            final_p = final_paths[p_idx]
            final_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = final_p.with_name(final_p.name + ".tmp")
            tmp_paths.append(tmp_p)
            sub_secs = sections if p_idx == 0 else [s for s in sections if s.part == p_idx]
            p_sizes_arg = part_sizes[1:] if (p_idx == 0 and extra_parts > 0) else None
            hdr_block = build_header_block(
                magic,
                VERSION_V3,
                part_sizes[p_idx],
                p_idx,
                extra_parts,
                pack_id,
                sub_secs,
                p_sizes_arg,
            )
            ops = [
                (src_p, 0, sec.offset, sec.size)
                for (_, src_p, _), sec in zip(inputs, sections)
                if sec.part == p_idx
            ]
            _write_temp_part(tmp_p, part_sizes[p_idx], ops, hdr_block)

        for p_idx in range(total_parts):
            for sec in sections:
                if sec.part == p_idx:
                    got = hash_file_range(tmp_paths[p_idx], sec.offset, sec.size)
                    if got != sec.sha256:
                        raise ValueError(f"read-back SHA-256 verification failed for {sec.name!r}")

        for p_idx in range(total_parts - 1, -1, -1):
            _atomic_commit_file(tmp_paths[p_idx], final_paths[p_idx])
    except Exception:
        for tp in tmp_paths:
            if tp.exists():
                tp.unlink()
        raise

    return final_paths


def _verify_split_part_readback(tmp_path: Path, secs: list[SectionMeta]) -> None:
    for sec in secs:
        got = hash_file_range(tmp_path, sec.offset, sec.size)
        if got != sec.sha256:
            raise ValueError(f"read-back SHA-256 verification failed for section {sec.name!r}")


def cmd_split(
    single_path: Path,
    max_part_bytes: int,
    in_place: bool = False,
    out_dir: Path | None = None,
) -> list[Path]:
    hdr, orig_sections, orig_paths, _ = read_pack_metadata(single_path)
    if hdr.extra_parts != 0:
        raise ValueError(f"{single_path.name}: input is already a multi-part pack")

    placements, part_sizes = plan_part_layout(
        [(s.name, s.size) for s in orig_sections], max_part_bytes
    )
    total_parts = len(part_sizes)
    if total_parts <= 1:
        return [single_path]
    extra_parts = total_parts - 1

    new_sections: list[SectionMeta] = []
    for orig, (part_idx, new_off) in zip(orig_sections, placements):
        new_sections.append(
            SectionMeta(
                name=orig.name,
                part=part_idx,
                offset=new_off,
                size=orig.size,
                sha256=orig.sha256,
            )
        )
    new_pack_id = compute_canonical_pack_id(new_sections)

    if in_place:
        p1_final = single_path if single_path.stem.endswith("-01") else multipart_base_path(single_path)
    else:
        base_target = (out_dir / single_path.name) if out_dir is not None else single_path
        p1_final = multipart_base_path(base_target)
    p1_final.parent.mkdir(parents=True, exist_ok=True)
    final_paths = [p1_final] + [sibling_part_path(p1_final, p + 1) for p in range(1, total_parts)]

    tmp_extra: list[tuple[int, Path, Path]] = []
    try:
        for p_idx in range(1, total_parts):
            final_p = final_paths[p_idx]
            tmp_p = final_p.with_name(final_p.name + ".tmp")
            sub_secs = [s for s in new_sections if s.part == p_idx]
            hdr_block = build_header_block(
                hdr.magic,
                VERSION_V3,
                part_sizes[p_idx],
                p_idx,
                extra_parts,
                new_pack_id,
                sub_secs,
                None,
            )
            ops = [
                (orig_paths[orig.part], orig.offset, new_s.offset, orig.size)
                for orig, new_s in zip(orig_sections, new_sections)
                if new_s.part == p_idx
            ]
            tmp_extra.append((p_idx, tmp_p, final_p))
            _write_temp_part(tmp_p, part_sizes[p_idx], ops, hdr_block)
            _verify_split_part_readback(tmp_p, sub_secs)

        for _, tmp_p, final_p in tmp_extra:
            _atomic_commit_file(tmp_p, final_p)

        p1_hdr = build_header_block(
            hdr.magic,
            VERSION_V3,
            part_sizes[0],
            0,
            extra_parts,
            new_pack_id,
            new_sections,
            part_sizes[1:],
        )

        if in_place and all(
            orig.offset == new_s.offset
            for orig, new_s in zip(orig_sections, new_sections)
            if new_s.part == 0
        ):
            p1_secs = [s for s in new_sections if s.part == 0]
            _verify_split_part_readback(single_path, p1_secs)
            with single_path.open("r+b") as f:
                f.seek(0)
                f.write(p1_hdr)
                f.truncate(part_sizes[0])
                f.flush()
                os.fsync(f.fileno())
            if single_path != p1_final:
                _atomic_commit_file(single_path, p1_final)
        else:
            p1_tmp = p1_final.with_name(p1_final.name + ".tmp")
            ops = [
                (orig_paths[orig.part], orig.offset, new_s.offset, orig.size)
                for orig, new_s in zip(orig_sections, new_sections)
                if new_s.part == 0
            ]
            try:
                _write_temp_part(p1_tmp, part_sizes[0], ops, p1_hdr)
                _verify_split_part_readback(p1_tmp, [s for s in new_sections if s.part == 0])
                _atomic_commit_file(p1_tmp, p1_final)
                if in_place and single_path != p1_final and single_path.exists():
                    single_path.unlink()
            except Exception:
                if p1_tmp.exists():
                    p1_tmp.unlink()
                raise
    except Exception:
        for _, tmp_p, _ in tmp_extra:
            if tmp_p.exists():
                tmp_p.unlink()
        raise

    return final_paths


def cmd_join(part1_path: Path, out_path: Path) -> Path:
    hdr, orig_sections, orig_paths, _ = read_pack_metadata(part1_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")

    new_sections: list[SectionMeta] = []
    cursor = HEADER_BYTES
    for orig in orig_sections:
        off = align_up(cursor, SECTION_ALIGN_BYTES)
        new_sections.append(
            SectionMeta(name=orig.name, part=0, offset=off, size=orig.size, sha256=orig.sha256)
        )
        cursor = off + orig.size
    total_bytes = cursor

    hdr_block = build_header_block(
        hdr.magic,
        VERSION_V3,
        total_bytes,
        0,
        0,
        b"\x00" * 32,
        new_sections,
        None,
    )
    ops = [
        (orig_paths[orig.part], orig.offset, new_s.offset, orig.size)
        for orig, new_s in zip(orig_sections, new_sections)
    ]
    try:
        _write_temp_part(tmp_path, total_bytes, ops, hdr_block)
        _verify_split_part_readback(tmp_path, new_sections)
        _atomic_commit_file(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return out_path


def _gib_to_bytes(gib: float) -> int:
    val = int(round(gib * (1 << 30)))
    if val < SECTION_ALIGN_BYTES:
        raise ValueError("--max-part-gib must be at least 2 MiB")
    return val


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Seppia Pack v3 offline builder/splitter/joiner/verifier")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build a single-file or multi-part Pack v3 archive")
    p_build.add_argument("output", type=Path)
    p_build.add_argument("--section", action="append", default=[], required=True)
    p_build.add_argument("--max-part-gib", type=float, default=480.0)
    p_build.add_argument("--max-part-bytes", type=int, default=None)
    p_build.add_argument("--magic", choices=("SEPPIAMF", "BASALTMF"), default="SEPPIAMF")

    p_split = sub.add_parser("split", help="Split a single-file Pack v3 archive into parts")
    p_split.add_argument("input", type=Path)
    p_split.add_argument("--max-part-gib", type=float, default=480.0)
    p_split.add_argument("--max-part-bytes", type=int, default=None)
    p_split.add_argument("--in-place", action="store_true")
    p_split.add_argument("-o", "--out-dir", type=Path, default=None)

    p_join = sub.add_parser("join", help="Join a multi-part Pack v3 archive into a single file")
    p_join.add_argument("input", type=Path)
    p_join.add_argument("-o", "--output", type=Path, required=True)

    p_verify = sub.add_parser("verify", help="Verify Pack v3 headers, pack_id, and section SHA-256")
    p_verify.add_argument("input", type=Path)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "build":
            limit = args.max_part_bytes if args.max_part_bytes is not None else _gib_to_bytes(args.max_part_gib)
            paths = cmd_build(args.output, args.section, limit, args.magic.encode("ascii"))
            for p in paths:
                print(p)
        elif args.cmd == "split":
            limit = args.max_part_bytes if args.max_part_bytes is not None else _gib_to_bytes(args.max_part_gib)
            paths = cmd_split(args.input, limit, in_place=args.in_place, out_dir=args.out_dir)
            for p in paths:
                print(p)
        elif args.cmd == "join":
            out = cmd_join(args.input, args.output)
            print(out)
        elif args.cmd == "verify":
            verify_pack(args.input)
            print(f"OK: {args.input}")
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
