#!/usr/bin/env python3
"""Validate deploy/ Enterprise Ops Pack & web/ offline guarantees against src/serve/metrics.cpp."""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_ALERTS = {
    "SeppiaKvCacheHigh",
    "SeppiaTtftSlaBreach",
    "SeppiaGpuThermalThrottle",
    "SeppiaGpuPowerThrottle",
    "SeppiaGpuEccUncorrected",
    "SeppiaPreemptionStorm",
    "SeppiaServerDrainingStuck",
}


def extract_emitted_metrics(metrics_cpp: Path) -> set[str]:
    text = metrics_cpp.read_text(encoding="utf-8")
    names: set[str] = set()
    for m in re.finditer(r'append_header\s*\(\s*out\s*,\s*"(seppia_[a-z0-9_]+)"', text):
        names.add(m.group(1))
    for m in re.finditer(r'render_histogram\s*\(\s*out\s*,\s*"(seppia_[a-z0-9_]+)"', text):
        base = m.group(1)
        names.add(base)
        names.add(base + "_bucket")
        names.add(base + "_sum")
        names.add(base + "_count")
    return names


def extract_referenced_metrics(text: str) -> set[str]:
    return set(re.findall(r"\bseppia_[a-z][a-z0-9_]*\b", text))


def validate_deploy_tree(root: Path, emitted: set[str]) -> list[str]:
    errors: list[str] = []

    dash_path = root / "deploy/grafana/seppia-dashboard.json"
    if not dash_path.is_file():
        return [f"missing {dash_path}"]
    try:
        dash = json.loads(dash_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return [f"invalid JSON in {dash_path}: {e}"]
    if not isinstance(dash.get("panels"), list) or len(dash["panels"]) < 10:
        errors.append("grafana dashboard must define panels across all 5 rows")
    for m in sorted(extract_referenced_metrics(dash_path.read_text(encoding="utf-8"))):
        if m not in emitted:
            errors.append(f"grafana references unknown metric: {m}")

    alerts_path = root / "deploy/prometheus/seppia-alerts.yaml"
    if not alerts_path.is_file():
        errors.append(f"missing {alerts_path}")
    else:
        alerts_txt = alerts_path.read_text(encoding="utf-8")
        found_alerts = set(re.findall(r"-\s+alert:\s+(\S+)", alerts_txt))
        missing = REQUIRED_ALERTS - found_alerts
        if missing:
            errors.append(f"missing required Prometheus alerts: {sorted(missing)}")
        for m in sorted(extract_referenced_metrics(alerts_txt)):
            if m not in emitted:
                errors.append(f"alerts reference unknown metric: {m}")

    relabel_path = root / "deploy/prometheus/vllm-relabel.yaml"
    if not relabel_path.is_file():
        errors.append(f"missing {relabel_path}")
    else:
        relabel_txt = relabel_path.read_text(encoding="utf-8")
        for m in sorted(extract_referenced_metrics(relabel_txt)):
            if m not in emitted:
                errors.append(f"vllm-relabel references unknown metric: {m}")

    dockerfile = root / "deploy/docker/Dockerfile"
    if not dockerfile.is_file():
        errors.append(f"missing {dockerfile}")
    else:
        df_txt = dockerfile.read_text(encoding="utf-8")
        if "USER 10001" not in df_txt:
            errors.append("Dockerfile must drop privileges to USER 10001")
        if "HEALTHCHECK" not in df_txt or "/health" not in df_txt:
            errors.append("Dockerfile must define HEALTHCHECK against /health")
        if "8003" not in df_txt or "9090" not in df_txt:
            errors.append("Dockerfile must expose ports 8003 and 9090")

    compose = root / "deploy/docker/docker-compose.yml"
    if not compose.is_file():
        errors.append(f"missing {compose}")
    else:
        cc_txt = compose.read_text(encoding="utf-8")
        if "127.0.0.1:9090:9090" not in cc_txt:
            errors.append("docker-compose.yml must bind admin port 9090 to 127.0.0.1")

    deploy_yaml = root / "deploy/k8s/deployment.yaml"
    if not deploy_yaml.is_file():
        errors.append(f"missing {deploy_yaml}")
    else:
        dy = deploy_yaml.read_text(encoding="utf-8")
        for req in ("startupProbe:", "livenessProbe:", "readinessProbe:", "/ready",
                    "preStop:", "/admin/drain", "terminationGracePeriodSeconds: 60"):
            if req not in dy:
                errors.append(f"k8s deployment missing required field: {req}")

    sm_yaml = root / "deploy/k8s/servicemonitor.yaml"
    if not sm_yaml.is_file():
        errors.append(f"missing {sm_yaml}")
    else:
        sm = sm_yaml.read_text(encoding="utf-8")
        if "kind: ServiceMonitor" not in sm or "/metrics" not in sm:
            errors.append("k8s ServiceMonitor must scrape /metrics")

    np_yaml = root / "deploy/k8s/networkpolicy.yaml"
    if not np_yaml.is_file():
        errors.append(f"missing {np_yaml}")
    else:
        np = np_yaml.read_text(encoding="utf-8")
        if "kind: NetworkPolicy" not in np or "9090" not in np:
            errors.append("k8s NetworkPolicy must isolate admin port 9090")

    svc_yaml = root / "deploy/k8s/service.yaml"
    if not svc_yaml.is_file():
        errors.append(f"missing {svc_yaml}")

    return errors


def validate_web_assets(root: Path) -> list[str]:
    errors: list[str] = []
    ext_res_rx = re.compile(
        r'(?:href|src)\s*=\s*["\']https?://|url\s*\(\s*["\']?https?://|fonts\.googleapis\.com|fonts\.gstatic\.com',
        re.IGNORECASE,
    )
    for rel in ("web/index.html", "web/admin.html"):
        p = root / rel
        if not p.is_file():
            errors.append(f"missing {p}")
            continue
        txt = p.read_text(encoding="utf-8")
        if ext_res_rx.search(txt):
            errors.append(f"{rel} contains external http(s):// asset load (must be 100% air-gapped)")
        if "<!--SEPPIA_I18N-->" not in txt:
            errors.append(f"{rel} missing <!--SEPPIA_I18N--> placeholder")
    admin_html = root / "web/admin.html"
    if admin_html.is_file() and admin_html.stat().st_size > 45 * 1024:
        errors.append(f"web/admin.html exceeds 45 KiB cap ({admin_html.stat().st_size} bytes)")
    return errors


def run_negative_self_tests(emitted: set[str]) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for rel in (
            "deploy/grafana/seppia-dashboard.json",
            "deploy/prometheus/seppia-alerts.yaml",
            "deploy/prometheus/vllm-relabel.yaml",
            "deploy/docker/Dockerfile",
            "deploy/docker/docker-compose.yml",
            "deploy/k8s/deployment.yaml",
            "deploy/k8s/service.yaml",
            "deploy/k8s/servicemonitor.yaml",
            "deploy/k8s/networkpolicy.yaml",
        ):
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text((ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

        dash_p = tmp / "deploy/grafana/seppia-dashboard.json"
        dash_p.write_text(
            dash_p.read_text(encoding="utf-8").replace(
                "seppia_server_draining", "seppia_bogus_metric_total"
            ),
            encoding="utf-8",
        )
        errs = validate_deploy_tree(tmp, emitted)
        assert any("seppia_bogus_metric_total" in e for e in errs), (
            f"phantom metric mutation not caught: {errs}"
        )

        dash_p.write_text((ROOT / "deploy/grafana/seppia-dashboard.json").read_text(encoding="utf-8"), encoding="utf-8")
        dep_p = tmp / "deploy/k8s/deployment.yaml"
        dep_p.write_text(dep_p.read_text(encoding="utf-8").replace("preStop:", "noop:"), encoding="utf-8")
        errs = validate_deploy_tree(tmp, emitted)
        assert any("preStop" in e for e in errs), f"missing preStop mutation not caught: {errs}"

        dep_p.write_text((ROOT / "deploy/k8s/deployment.yaml").read_text(encoding="utf-8"), encoding="utf-8")
        (tmp / "deploy/k8s/networkpolicy.yaml").unlink()
        errs = validate_deploy_tree(tmp, emitted)
        assert any("networkpolicy" in e for e in errs), f"missing NetworkPolicy mutation not caught: {errs}"


def main() -> int:
    emitted = extract_emitted_metrics(ROOT / "src/serve/metrics.cpp")
    assert len(emitted) >= 25, f"expected >=25 emitted metrics, got {len(emitted)}"
    errors = validate_deploy_tree(ROOT, emitted) + validate_web_assets(ROOT)
    if errors:
        for e in errors:
            print(f"[test_deploy_pack] FAIL: {e}", file=sys.stderr)
        return 1
    run_negative_self_tests(emitted)
    print(f"[test_deploy_pack] OK ({len(emitted)} metrics verified, negative self-tests passed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
