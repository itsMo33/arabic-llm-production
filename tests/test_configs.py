"""The compose file, Prometheus config and dashboard must agree with the API code."""

import json
import re
from pathlib import Path

import yaml

from service import main

ROOT = Path(__file__).parents[1]


def read_yaml(path: str) -> dict:
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def test_compose_ports_are_local_only():
    for name, service in read_yaml("docker-compose.yml")["services"].items():
        for port in service.get("ports", []):
            assert port.startswith("127.0.0.1:"), f"{name} exposes {port}"


def test_prometheus_targets_are_compose_services():
    services = read_yaml("docker-compose.yml")["services"]
    for job in read_yaml("monitoring/prometheus.yml")["scrape_configs"]:
        for target in job["static_configs"][0]["targets"]:
            assert target.split(":")[0] in services


def test_dashboard_uses_metrics_the_api_exports():
    dashboard = json.loads((ROOT / "monitoring/grafana/dashboards/summarizer.json").read_text(encoding="utf-8"))
    used = set(re.findall(r"summarizer_\w+", json.dumps([p["targets"] for p in dashboard["panels"]])))
    exported = main.generate_latest().decode()
    assert used
    for metric in used:
        assert re.sub(r"_(bucket|total)$", "", metric) in exported, metric
