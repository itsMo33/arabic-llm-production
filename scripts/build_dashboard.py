"""Write the Grafana dashboard JSON. Edit the panels here, not in the JSON."""

import json
from pathlib import Path

OK = '{path="/summarize",status="200"}'
ALL = '{path="/summarize"}'
BUCKETS = f"sum by (le) (rate(summarizer_request_seconds_bucket{ALL}[1m]))"
PANELS = [
    ("Requests per second", "reqps", [(f"sum by (status) (rate(summarizer_requests_total{ALL}[1m]))", "{{status}}")]),
    (
        "API latency",
        "s",
        [(f"histogram_quantile({q}, {BUCKETS})", name) for q, name in ((0.5, "p50"), (0.95, "p95"), (0.99, "p99"))],
    ),
    (
        "Tokens per second",
        "short",
        [("sum by (kind) (rate(summarizer_tokens_total[1m]))", "{{kind}}")],
    ),
    (
        "Error rate",
        "percentunit",
        [
            (
                '(sum(rate(summarizer_requests_total{path="/summarize",status=~"5.."}[1m])) or vector(0))'
                f" / clamp_min(sum(rate(summarizer_requests_total{ALL}[1m])), 0.001)",
                "5xx share",
            )
        ],
    ),
    (
        "Queue",
        "short",
        [
            ("summarizer_requests_in_flight", "in flight (API)"),
            ("sum(vllm:num_requests_running)", "running (vLLM)"),
            ("sum(vllm:num_requests_waiting)", "waiting (vLLM)"),
        ],
    ),
    (
        "vLLM time to first token",
        "s",
        [
            (
                f"histogram_quantile({q}, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[1m])))",
                name,
            )
            for q, name in ((0.5, "p50"), (0.95, "p95"))
        ],
    ),
]


def main() -> None:
    panels = []
    for i, (title, unit, targets) in enumerate(PANELS):
        panels.append(
            {
                "id": i + 1,
                "title": title,
                "type": "timeseries",
                "datasource": {"type": "prometheus", "uid": "prometheus"},
                "gridPos": {"h": 8, "w": 12, "x": 12 * (i % 2), "y": 8 * (i // 2)},
                "fieldConfig": {
                    "defaults": {"unit": unit, "min": 0, **({"max": 1} if unit == "percentunit" else {})},
                    "overrides": [],
                },
                "targets": [
                    {"refId": chr(65 + j), "expr": expr, "legendFormat": legend}
                    for j, (expr, legend) in enumerate(targets)
                ],
            }
        )
    dashboard = {
        "uid": "arabic-summarizer",
        "title": "Arabic Summarizer",
        "refresh": "5s",
        "time": {"from": "now-15m", "to": "now"},
        "schemaVersion": 39,
        "panels": panels,
    }
    out = Path(__file__).parents[1] / "monitoring/grafana/dashboards/summarizer.json"
    out.write_text(json.dumps(dashboard, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
