#!/usr/bin/env python3
"""Static performance & correctness linter for seppia (src/ & include/).

Ported 1:1 from tela and extended for LLM decode and layer-boundary invariants:
fails (exit 1) on ANY unannotated violation with zero baseline file and zero
file-level exemptions. Route routine cold-path syncs/pins through semantic
core helpers (`cuda::sync_download`, `cuda::sync_setup`, `cuda::sync_diagnostic`,
`cuda::drain_teardown`, `cuda::try_pin`); reserve `// perf-lint-ok: <reason>`
strictly for irreducible raw barriers (VMM teardown, bench timing fences).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
SCAN_ROOTS = (ROOT / "src", ROOT / "include")

HOT_DIRS = (
    "src/nn/",
    "src/lora/",
    "src/models/",
    "src/kernels/",
    "src/tier/",
    "src/edit/",
    "src/engine/live.cpp",
    "src/engine/session.",
    "src/engine/validate.",
)
PIN_DIRS = (
    "src/nn/",
    "src/lora/",
    "src/models/",
    "src/tier/",
    "src/edit/",
    "src/engine/live.cpp",
    "src/engine/session.",
    "src/engine/validate.",
)
KERNEL_NN_DIRS = ("src/kernels/", "src/nn/")
TEXT_DIRS = ("src/text/",)
COMMON_MODELS_DIR = "src/models/common/"
REGISTRY_FILE = "src/models/common/registry.cpp"
GETENV_ALLOWED_PREFIXES = ("src/cli/", "src/engine/options.cpp", "src/core/os.", "src/core/os/")
LT_ALLOWED_FILES = {"src/kernels/blas/blas.cpp"}

ALLOW_RE = re.compile(r"//\s*(?:perf-lint-ok:\s*(.+)|perf-lint:\s*allow\s*\(([^)]+)\))")
INLINE_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/")
STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"')

DEVICE_SYNC_RE = re.compile(r"\bcudaDeviceSynchronize\s*\(")
HOT_SYNC_ALLOC_RE = re.compile(
    r"\b(cudaStreamSynchronize|cudaMalloc|cudaFree|cudaMallocAsync|cudaFreeAsync|cudaMallocManaged)\s*\("
)
HOT_EVENT_SYNC_RE = re.compile(r"\bcudaEventSynchronize\s*\(")
HOT_DOT_SYNC_RE = re.compile(r"(?<!\.)\.\s*sync(?:_nothrow|_noexcept)?\s*\(")
PDL_WAIT_RE = re.compile(r"\bpdl_wait(?:_fenced)?\s*\(|griddepcontrol\.wait\b")
PDL_LAUNCH_RE = re.compile(r"\b(pdl_launch|launch_pdl)\s*\(")
LOCAL_KERNEL_ALIAS_RE = re.compile(
    r"\b(?:constexpr\s+)?(?:const\s+)?auto\s+([A-Za-z_]\w*)\s*=\s*&?\s*([A-Za-z_][\w:]*)"
)
CUDA_QUAL_RE = re.compile(r"\b(__global__|__device__)\b")
COMMENT_OR_STR_RE = re.compile(r'"(?:\\.|[^"\\])*"|(?<![0-9A-Fa-f])\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*[\s\S]*?\*/')
CALL_IDENT_RE = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*>\s*)?\(")
CUDA_SIG_SKIP = frozenset(
    {
        "__launch_bounds__",
        "alignas",
        "decltype",
        "noexcept",
        "requires",
        "__attribute__",
        "if",
        "for",
        "while",
        "switch",
        "sizeof",
        "static_assert",
        "operator",
        "return",
    }
)
LT_HEURISTIC_RE = re.compile(r"\bcublasLtMatmulAlgoGetHeuristic\s*\(")
HOT_GETENV_RE = re.compile(r"\b(?:std::)?getenv\s*\(")
STATIC_DEV_MAILBOX_RE = re.compile(
    r"(?:\bstatic\s+__device__\s+(?!const\b|constexpr\b|__constant__\b)"
    r"|\b__device__\s+static\s+(?!const\b|constexpr\b|__constant__\b)"
    r"|\b__device__\s+(?!const\b|constexpr\b|__constant__\b|inline\b|__forceinline__\b|__host__\b)(?:alignas\s*\([^)]*\)\s*)?[^(;]*\[)"
)
UNBOUNDED_PIN_RE = re.compile(
    r"(?:\b(?:PinnedHost|MappedHost)(?:\s+\w+)?\s*[({](?!\s*[)}])"
    r"|\bmake_unique\s*<\s*(?:[\w:]+::)?(?:PinnedHost|MappedHost)\s*>\s*[({](?!\s*[)}])"
    r"|\bcuda(?:HostRegister|HostAlloc|MallocHost)\s*\()"
)

LAYER_INCLUDE_LEAK_RE = {
    "kernels": re.compile(r'#\s*include\s*["<](?:lora/|nn/|models/|engine/|serve/|cli/|text/)'),
    "lora": re.compile(r'#\s*include\s*["<](?:nn/|models/|engine/|serve/|cli/|text/)'),
    "nn": re.compile(r'#\s*include\s*["<](?:models/|engine/|serve/|cli/|text/)'),
    "text": re.compile(r'#\s*include\s*["<](?:kernels/|lora/|nn/|models/|engine/|serve/|cli/)'),
    "common": re.compile(r'#\s*include\s*["<](?:models/(?!common/)|engine/|serve/|cli/)'),
}
MODEL_PRED_LEAK_RE = re.compile(
    r"\b(?:is|has)_(?:inkling\w*|qwen\w*|dspark\w*|llama\w*|gemma\w*|deepseek\w*|minimax\w*)\s*(?:\(|=)",
    re.IGNORECASE,
)
MODEL_NAME_LEAK_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"inkling\w*|qwen\w*|dspark\w*|llama\w*|gemma(?:[0-9_]\w*|$)|deepseek\w*|minimax\w*|"
    r"unused_200054|content_model_end_sampling|content_invoke_tool\w*"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)
TEXT_MODEL_NAME_LEAK_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"inkling\w*|qwen4\w*|dspark\w*|llama\w*|gemma(?:[0-9_]\w*|$)|deepseek\w*|minimax\w*|"
    r"unused_200054|content_model_end_sampling|content_invoke_tool\w*|"
    r"message_model|message_user|message_system|message_tool|end_message|"
    r"im_start|im_end|image_pad"
    r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)


class Finding(NamedTuple):
    file: str
    line: int
    rule: str
    message: str


class CudaFunc(NamedTuple):
    kind: str
    name: str
    start_line: int
    end_line: int
    direct_wait: bool
    callees: frozenset[str]


def strip_comments_and_mask(text: str) -> tuple[str, str]:
    """Return (comment_free, masked_strings) preserving 1:1 line numbers and offsets."""
    cf_parts: list[str] = []
    mk_parts: list[str] = []
    pos = 0
    for m in COMMENT_OR_STR_RE.finditer(text):
        if m.start() > pos:
            chunk = text[pos : m.start()]
            cf_parts.append(chunk)
            mk_parts.append(chunk)
        tok = m.group(0)
        if tok.startswith("//"):
            pass
        elif tok.startswith("/*"):
            nls = "\n" * tok.count("\n")
            cf_parts.append(nls)
            mk_parts.append(nls)
        else:
            cf_parts.append(tok)
            mk_parts.append("".join("\n" if ch == "\n" else " " for ch in tok))
        pos = m.end()
    if pos < len(text):
        tail = text[pos:]
        cf_parts.append(tail)
        mk_parts.append(tail)
    return "".join(cf_parts), "".join(mk_parts)


def _skip_balanced(s: str, i: int, open_ch: str, close_ch: str) -> int:
    depth = 1
    i += 1
    n = len(s)
    while i < n and depth > 0:
        ch = s[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
        i += 1
    return i


def index_cuda_functions(comment_free: str, masked: str) -> list[CudaFunc]:
    """Parse __global__ and __device__ function bodies for PDL wait & device-scope checks."""
    funcs: list[CudaFunc] = []
    n = len(masked)
    cursor = 0
    for m in CUDA_QUAL_RE.finditer(masked):
        if m.start() < cursor:
            continue
        kind = m.group(1)
        i = m.end()
        func_name: str | None = None
        last_ident: str | None = None
        body_start = -1
        while i < n:
            ch = masked[i]
            if ch in ";=":
                break
            if ch == "{":
                if func_name:
                    body_start = i
                break
            if ch == "(":
                if last_ident in ("__launch_bounds__", "alignas", "decltype", "noexcept", "requires", "__attribute__"):
                    i = _skip_balanced(masked, i, "(", ")")
                    last_ident = None
                    continue
                if last_ident and last_ident not in CUDA_SIG_SKIP:
                    func_name = last_ident
                i = _skip_balanced(masked, i, "(", ")")
                last_ident = None
                continue
            if ch == "<":
                i = _skip_balanced(masked, i, "<", ">")
                continue
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < n and (masked[j].isalnum() or masked[j] == "_"):
                    j += 1
                ident = masked[i:j]
                if ident in ("__global__", "__device__") and ident == "__global__":
                    kind = "__global__"
                elif ident not in ("__host__", "__forceinline__", "__noinline__", "const", "constexpr", "inline", "static", "volatile"):
                    last_ident = ident
                i = j
                continue
            i += 1
        if body_start < 0 or not func_name:
            continue
        body_end = _skip_balanced(masked, body_start, "{", "}")
        start_line = masked.count("\n", 0, body_start) + 1
        end_line = masked.count("\n", 0, body_end) + 1
        body_cf = comment_free[body_start:body_end]
        body_mk = masked[body_start:body_end]
        direct_wait = bool(PDL_WAIT_RE.search(body_cf))
        callees = frozenset(cm.group(1) for cm in CALL_IDENT_RE.finditer(body_mk) if cm.group(1) not in CUDA_SIG_SKIP)
        funcs.append(CudaFunc(kind, func_name, start_line, end_line, direct_wait, callees))
        cursor = body_end
    return funcs


def parse_pdl_launch_calls(masked: str) -> list[tuple[str, int, int, list[str]]]:
    """Return (callee, start_line, end_line, args) for each pdl_launch/launch_pdl call."""
    calls: list[tuple[str, int, int, list[str]]] = []
    n = len(masked)
    for m in PDL_LAUNCH_RE.finditer(masked):
        prefix = masked[max(0, m.start() - 32) : m.start()].rstrip()
        if prefix.endswith(("cudaError_t", "void", "auto")):
            continue
        callee = m.group(1)
        min_args = 5 if callee == "launch_pdl" else 6
        i = m.end()
        paren = 1
        brace = 0
        bracket = 0
        angle = 0
        start = i
        args: list[str] = []
        while i < n and paren > 0:
            ch = masked[i]
            if ch == "(":
                paren += 1
            elif ch == ")":
                paren -= 1
                if paren == 0:
                    args.append(masked[start:i].strip())
                    break
            elif ch == "{":
                brace += 1
            elif ch == "}" and brace > 0:
                brace -= 1
            elif ch == "[":
                bracket += 1
            elif ch == "]" and bracket > 0:
                bracket -= 1
            elif paren == 1 and brace == 0 and bracket == 0 and len(args) == 0:
                if ch == "<":
                    angle += 1
                elif ch == ">" and angle > 0:
                    angle -= 1
                elif ch == "," and angle == 0:
                    args.append(masked[start:i].strip())
                    start = i + 1
            elif ch == "," and paren == 1 and brace == 0 and bracket == 0:
                args.append(masked[start:i].strip())
                start = i + 1
            i += 1
        if paren == 0 and len(args) >= min_args:
            start_line = masked.count("\n", 0, m.start()) + 1
            end_line = masked.count("\n", 0, i) + 1
            calls.append((callee, start_line, end_line, args))
    return calls


def resolve_local_kernel_alias(masked_lines: list[str], start_ln: int, kname: str) -> str:
    """Resolve `auto fn = some_kernel<...>;` within the preceding 24 lines."""
    lo = max(0, start_ln - 25)
    window = "\n".join(masked_lines[lo : start_ln - 1])
    resolved = kname
    for m in LOCAL_KERNEL_ALIAS_RE.finditer(window):
        if m.group(1) == kname:
            resolved = m.group(2).rsplit("::", 1)[-1].strip()
    return resolved


def extract_kernel_name(arg0: str) -> str:
    s = arg0.lstrip("& \t\r\n")
    s = s.split("<", 1)[0].strip()
    return s.rsplit("::", 1)[-1].strip()


LAMBDA_CONSTEXPR_RE = re.compile(
    r"\bconstexpr\s+(?:[A-Za-z_][\w:<>]*\s+)+(?:const\s+)?([A-Za-z_]\w*)\s*="
)
LAMBDA_PRECEDE_OK = frozenset("(,={;:?&|!+-*/^~<>")
LAMBDA_PRECEDE_KW = frozenset({"return", "co_return", "else", "do", "case", "throw"})


def _prev_token_allows_lambda(s: str, pos: int) -> bool:
    i = pos - 1
    while i >= 0 and s[i].isspace():
        i -= 1
    if i < 0:
        return True
    ch = s[i]
    if ch in LAMBDA_PRECEDE_OK:
        return True
    if ch.isalnum() or ch == "_":
        j = i
        while j >= 0 and (s[j].isalnum() or s[j] == "_"):
            j -= 1
        return s[j + 1 : i + 1] in LAMBDA_PRECEDE_KW
    return False


def _parse_lambdas(masked: str) -> list[tuple[int, int, int, bool]]:
    """Return (cap_start, body_start, body_end, is_generic) for every lambda in masked C++/CUDA."""
    out: list[tuple[int, int, int, bool]] = []
    n = len(masked)
    i = 0
    while i < n:
        if masked[i] != "[" or not _prev_token_allows_lambda(masked, i):
            i += 1
            continue
        cap_start = i
        cap_end = _skip_balanced(masked, i, "[", "]")
        if cap_end <= cap_start + 1 or cap_end > n:
            i += 1
            continue
        # Reject C++ attributes [[...]]
        if cap_start + 1 < n and masked[cap_start + 1] == "[":
            i = cap_end
            continue
        j = cap_end
        while j < n and masked[j].isspace():
            j += 1
        is_generic = False
        if j < n and masked[j] == "<":
            is_generic = True
            j = _skip_balanced(masked, j, "<", ">")
            while j < n and masked[j].isspace():
                j += 1
        if j < n and masked[j] == "(":
            p_end = _skip_balanced(masked, j, "(", ")")
            params = masked[j + 1 : max(j + 1, p_end - 1)]
            if re.search(r"\bauto\b", params):
                is_generic = True
            j = p_end
        while j < n and masked[j] not in "{;":
            if masked[j] == "(":
                j = _skip_balanced(masked, j, "(", ")")
                continue
            if masked[j] == "-" and j + 1 < n and masked[j + 1] == ">":
                j += 2
                continue
            if masked[j] in "[]})":
                break
            j += 1
        if j < n and masked[j] == "{":
            body_end = _skip_balanced(masked, j, "{", "}")
            out.append((cap_start, j, body_end, is_generic))
        i = cap_end
    return out


def find_msvc_nested_lambda_captures(
    rel: str,
    masked: str,
    raw_lines: list[str],
    device_ranges: list[tuple[int, int]] | None = None,
) -> list[Finding]:
    """Detect host-side nested lambdas inside generic lambdas referencing outer constexpr locals (MSVC C3495)."""
    lambdas = _parse_lambdas(masked)
    if len(lambdas) < 2:
        return []
    dev_spans = device_ranges or []

    def in_device_body(line_no: int) -> bool:
        return any(lo <= line_no <= hi for lo, hi in dev_spans)

    findings: list[Finding] = []
    for idx_out, (o_cap, o_start, o_end, o_generic) in enumerate(lambdas):
        if not o_generic:
            continue
        o_ln = masked.count("\n", 0, o_cap) + 1
        if in_device_body(o_ln):
            continue
        children = [
            (i_cap, i_start, i_end)
            for idx_in, (i_cap, i_start, i_end, _) in enumerate(lambdas)
            if idx_in != idx_out and o_start < i_cap and i_end <= o_end
        ]
        if not children:
            continue
        # Extract constexpr locals declared in the outer lambda outside any child lambda
        outer_chars = list(masked[o_start:o_end])
        for i_cap, _, i_end in children:
            for k in range(max(0, i_cap - o_start), min(len(outer_chars), i_end - o_start)):
                if outer_chars[k] != "\n":
                    outer_chars[k] = " "
        outer_own = "".join(outer_chars)
        outer_consts = [
            m.group(1)
            for m in LAMBDA_CONSTEXPR_RE.finditer(outer_own)
            if not m.group(1).startswith("__")
        ]
        if not outer_consts:
            continue
        for i_cap, i_start, i_end in children:
            inner_body = masked[i_start:i_end]
            inner_redeclared = {m.group(1) for m in LAMBDA_CONSTEXPR_RE.finditer(inner_body)}
            cap_ln = masked.count("\n", 0, i_cap) + 1
            for cname in outer_consts:
                if cname in inner_redeclared:
                    continue
                hit = re.search(rf"\b{re.escape(cname)}\b", inner_body)
                if not hit:
                    continue
                hit_ln = masked.count("\n", 0, i_start + hit.start()) + 1
                if is_allowed(raw_lines, hit_ln - 1) or is_allowed(raw_lines, cap_ln - 1):
                    continue
                findings.append(
                    Finding(
                        rel,
                        hit_ln,
                        "msvc-nested-lambda-capture",
                        f"nested lambda references outer generic lambda constexpr '{cname}' "
                        "(MSVC C3495 in nvcc host code); re-declare constexpr inside inner lambda "
                        "or use a function pointer",
                    )
                )
    return findings


def resolve_pdl_waits(
    funcs_by_file: dict[str, list[CudaFunc]],
) -> tuple[dict[tuple[str, str], bool], dict[str, bool]]:
    """Compute transitive pdl_wait reachability across __device__ helpers and __global__ kernels."""
    device_funcs = [fn for fns in funcs_by_file.values() for fn in fns if fn.kind == "__device__"]
    wait_helpers = {fn.name for fn in device_funcs if fn.direct_wait}
    changed = True
    while changed:
        changed = False
        for fn in device_funcs:
            if fn.name not in wait_helpers and (fn.callees & wait_helpers):
                wait_helpers.add(fn.name)
                changed = True

    by_file: dict[tuple[str, str], bool] = {}
    by_name: dict[str, bool] = {}
    for rel, fns in funcs_by_file.items():
        for fn in fns:
            if fn.kind != "__global__":
                continue
            has_wait = fn.direct_wait or bool(fn.callees & wait_helpers)
            key = (rel, fn.name)
            by_file[key] = has_wait if key not in by_file else (by_file[key] and has_wait)
            by_name[fn.name] = has_wait if fn.name not in by_name else (by_name[fn.name] and has_wait)
    return by_file, by_name


def strip_line_comment(raw: str) -> str:
    in_str = False
    esc = False
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "/" and i + 1 < n and raw[i + 1] == "/":
            return raw[:i]
        i += 1
    return raw


def is_allowed(lines: list[str], idx: int) -> bool:
    if 0 <= idx < len(lines):
        if (m := ALLOW_RE.search(lines[idx])) and any(g and g.strip() for g in m.groups()):
            return True
    if idx - 1 >= 0 and lines[idx - 1].lstrip().startswith("//"):
        if (m := ALLOW_RE.search(lines[idx - 1])) and any(g and g.strip() for g in m.groups()):
            return True
    return False


def has_nearby(lines: list[str], idx: int, tokens: tuple[str, ...], window: int) -> bool:
    return any(any(t in lines[j] for t in tokens) for j in range(max(0, idx - window), min(len(lines), idx + window + 1)))


def layer_of(rel: str) -> str | None:
    if rel.startswith("src/kernels/"):
        return "kernels"
    if rel.startswith("src/lora/"):
        return "lora"
    if rel.startswith("src/nn/"):
        return "nn"
    if rel.startswith("src/text/"):
        return "text"
    if rel.startswith(COMMON_MODELS_DIR) and rel != REGISTRY_FILE:
        return "common"
    return None


def scan_file(
    path: Path,
    root: Path = ROOT,
    device_ranges: list[tuple[int, int]] | None = None,
    lines: list[str] | None = None,
) -> list[Finding]:
    rel = path.relative_to(root).as_posix()
    if lines is None:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[Finding] = []
    in_block = False
    is_hot = rel.startswith(HOT_DIRS)
    is_pin = rel.startswith(PIN_DIRS)
    is_getenv_forbidden = not rel.startswith(GETENV_ALLOWED_PREFIXES)
    is_kernel = rel.startswith("src/kernels/") or "/kernels/" in rel
    is_kernel_nn = rel.startswith(KERNEL_NN_DIRS)
    is_text = rel.startswith(TEXT_DIRS)
    layer = layer_of(rel)
    dev_spans = device_ranges or []

    def in_device_body(line_no: int) -> bool:
        return any(lo <= line_no <= hi for lo, hi in dev_spans)

    for idx, raw in enumerate(lines):
        s = raw.strip()
        if in_block:
            in_block = "*/" not in s
            continue
        if s.startswith("/*"):
            in_block = "*/" not in s
            continue
        if not s or s.startswith("//"):
            continue
        no_comment = INLINE_BLOCK_COMMENT_RE.sub("", strip_line_comment(raw))
        code = STRING_RE.sub('""', no_comment)
        if not code.strip():
            continue
        if is_allowed(lines, idx):
            continue

        ln = idx + 1
        if layer is not None:
            if m := LAYER_INCLUDE_LEAK_RE[layer].search(no_comment):
                out.append(
                    Finding(rel, ln, "layer-include-leak", f"forbidden upper-layer include '{m.group(0).strip()}' in {layer}")
                )
        if is_kernel_nn or is_text:
            if m := MODEL_PRED_LEAK_RE.search(no_comment):
                out.append(
                    Finding(rel, ln, "model-leak-identifier", f"model-specific predicate '{m.group(0).strip()}' in {layer}")
                )
            else:
                name_re = TEXT_MODEL_NAME_LEAK_RE if is_text else MODEL_NAME_LEAK_RE
                if m := name_re.search(no_comment):
                    out.append(
                        Finding(rel, ln, "model-leak-identifier", f"model-specific identifier/key '{m.group(1)}' in {layer}")
                    )
        if DEVICE_SYNC_RE.search(code):
            out.append(Finding(rel, ln, "device-sync", "cudaDeviceSynchronize() stalls all GPU streams"))
        if is_hot:
            if m := HOT_SYNC_ALLOC_RE.search(code):
                out.append(Finding(rel, ln, "hot-path-sync-alloc", f"{m.group(1)}() in hot-path file (use core/ semantic helpers)"))
            if "cudaEventSynchronize" in code and HOT_EVENT_SYNC_RE.search(code):
                out.append(Finding(rel, ln, "hot-event-sync", "cudaEventSynchronize() in hot-path file (use core/ semantic helpers)"))
            elif "sync" in code and HOT_DOT_SYNC_RE.search(code) and not in_device_body(ln):
                out.append(Finding(rel, ln, "hot-event-sync", "host event .sync()/.sync_noexcept() in hot-path file (use core/ semantic helpers)"))
            if rel not in LT_ALLOWED_FILES and LT_HEURISTIC_RE.search(code):
                out.append(Finding(rel, ln, "uncached-lt-heuristic", "cublasLtMatmulAlgoGetHeuristic() outside src/kernels/blas/blas.cpp"))
        if is_getenv_forbidden and HOT_GETENV_RE.search(code):
            out.append(Finding(rel, ln, "hot-getenv", "getenv() outside src/cli/, src/engine/options.cpp, or src/core/os/"))
        if is_kernel and STATIC_DEV_MAILBOX_RE.search(code):
            out.append(Finding(rel, ln, "static-device-mailbox", "mutable __device__ global mailbox (use caller Arena workspace)"))
        if is_pin and UNBOUNDED_PIN_RE.search(code):
            if not has_nearby(lines, idx, ("ram_available_bytes", "ram_total_bytes", "budget", "try_pin"), 25):
                out.append(Finding(rel, ln, "unbounded-pin", "Pinned/mapped host alloc without host-RAM budget check or cuda::try_pin()"))
    return out


def scan_tree(root: Path = ROOT) -> tuple[list[Finding], dict[str, int]]:
    counts = {
        "kernel_files": 0,
        "nn_files": 0,
        "text_files": 0,
        "common_files": 0,
        "hot_files": 0,
        "pin_files": 0,
    }
    scan_roots = (root / "src", root / "include")
    files: list[tuple[Path, str]] = []
    funcs_by_file: dict[str, list[CudaFunc]] = {}
    masked_by_file: dict[str, str] = {}
    raw_lines_by_file: dict[str, list[str]] = {}

    for scan_root in scan_roots:
        if not scan_root.is_dir():
            continue
        for path in sorted(scan_root.rglob("*")):
            if path.suffix not in {".cpp", ".cu", ".h", ".cuh"} or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            files.append((path, rel))
            if path.suffix in {".cu", ".cuh"}:
                text = path.read_text(encoding="utf-8", errors="replace")
                cf, mk = strip_comments_and_mask(text)
                funcs_by_file[rel] = index_cuda_functions(cf, mk)
                masked_by_file[rel] = mk
                raw_lines_by_file[rel] = text.splitlines()

    wait_by_file, wait_global = resolve_pdl_waits(funcs_by_file)

    findings: list[Finding] = []
    for path, rel in files:
        if rel.startswith("src/kernels/"):
            counts["kernel_files"] += 1
        if rel.startswith("src/nn/"):
            counts["nn_files"] += 1
        if rel.startswith("src/text/"):
            counts["text_files"] += 1
        if rel.startswith(COMMON_MODELS_DIR):
            counts["common_files"] += 1
        if rel.startswith(HOT_DIRS):
            counts["hot_files"] += 1
        if rel.startswith(PIN_DIRS):
            counts["pin_files"] += 1

        dev_spans = [(fn.start_line, fn.end_line) for fn in funcs_by_file.get(rel, ())]
        findings.extend(scan_file(path, root=root, device_ranges=dev_spans, lines=raw_lines_by_file.get(rel)))

        if rel in masked_by_file:
            findings.extend(
                find_msvc_nested_lambda_captures(
                    rel, masked_by_file[rel], raw_lines_by_file[rel], device_ranges=dev_spans
                )
            )

        if (
            rel in masked_by_file
            and rel not in {"src/kernels/common/pdl.cuh", "src/models/inkling2/kernels/draft/device.cuh"}
            and ("pdl_launch" in masked_by_file[rel] or "launch_pdl" in masked_by_file[rel])
        ):
            raw_lines = raw_lines_by_file[rel]
            masked_lines = masked_by_file[rel].splitlines()
            for callee, start_ln, end_ln, args in parse_pdl_launch_calls(masked_by_file[rel]):
                if any(is_allowed(raw_lines, ln - 1) for ln in range(start_ln, end_ln + 1)):
                    continue
                enable_idx = 4 if callee == "launch_pdl" else 5
                if re.fullmatch(r"(?:false|0)", args[enable_idx].strip()):
                    continue
                kname = extract_kernel_name(args[0])
                has_wait = wait_by_file.get((rel, kname), wait_global.get(kname, False))
                if not has_wait:
                    resolved = resolve_local_kernel_alias(masked_lines, start_ln, kname)
                    if resolved != kname:
                        kname = resolved
                        has_wait = wait_by_file.get((rel, kname), wait_global.get(kname, False))
                if not has_wait:
                    findings.append(
                        Finding(
                            rel,
                            start_ln,
                            "pdl-missing-wait",
                            f"{callee}({kname}, ...) enables PDL but kernel lacks pdl_wait()/pdl_wait_fenced()",
                        )
                    )
    return findings, counts


def print_findings(findings: list[Finding], header: str) -> None:
    print(f"{header}: {len(findings)} violation(s)")
    for rule, count in sorted(Counter(f.rule for f in findings).items()):
        print(f"  - {rule}: {count}")
    if findings:
        print("By file:")
        for fname, count in sorted(Counter(f.file for f in findings).items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  - {fname}: {count}")
    for f in findings:
        print(f"{f.file}:{f.line}: [{f.rule}] {f.message}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static performance & correctness linter for seppia")
    parser.add_argument("--report", action="store_true", help="Print full breakdown by rule & file and exit 0")
    parser.add_argument("--strict", action="store_true", help="Fail (exit 1) on any violation (default)")
    args = parser.parse_args(argv)
    findings, counts = scan_tree()
    missing = [k for k, v in counts.items() if v == 0]
    if missing:
        print(f"perf-lint SELF-CHECK FAILED: empty category counts: {missing} (counts={counts})", file=sys.stderr)
        return 1
    if args.report and not args.strict:
        print_findings(findings, "perf-lint report")
        return 0
    if findings:
        print_findings(findings, "perf-lint FAILED")
        print("\nUse core/ semantic helpers or justify irreducible raw barriers with `// perf-lint-ok: <reason>`.")
        return 1
    print(f"perf-lint OK (0 violations; {counts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
