#!/usr/bin/env python3
"""
Feed a running DOS API with live metrics from Prometheus.

Every interval this reads one snapshot of per-service metrics from Prometheus
(see ``dos_sentinel.ingestion.prometheus``), sends it to ``POST /analyze`` and prints
any flagged services and likely root causes.

Examples:
    python scripts/watch_prometheus.py --prometheus http://localhost:9090
    python scripts/watch_prometheus.py --config config.yaml --once
    AUTH_API_KEY=... python scripts/watch_prometheus.py --api http://dos:8000

Queries, the service label and dependency edges come from the ``prometheus_source``
section of config.yaml (or the defaults); ``--prometheus`` overrides the URL.
"""

import argparse
import asyncio
import json
import os
import sys

import aiohttp

from dos_sentinel.config import load_config
from dos_sentinel.ingestion.prometheus import PrometheusIngestor


async def watch(args: argparse.Namespace) -> int:
    source = load_config(args.config).prometheus_source.model_dump()
    if args.prometheus:
        source["url"] = args.prometheus
    ingestor = PrometheusIngestor(source)
    interval = args.interval or source["scrape_interval"]

    headers = {"X-API-Key": os.environ["AUTH_API_KEY"]} if os.getenv("AUTH_API_KEY") else {}
    async with aiohttp.ClientSession(headers=headers) as http:
        while True:
            snapshot = await ingestor.fetch_snapshot()
            if not snapshot["metrics"]:
                print("No complete service metrics returned; check your queries", file=sys.stderr)
            elif args.dry_run:
                print(json.dumps(snapshot, indent=2))
            else:
                async with http.post(f"{args.api.rstrip('/')}/analyze", json=snapshot) as resp:
                    body = await resp.json(content_type=None)
                    if resp.status != 200:
                        print(f"/analyze returned {resp.status}: {body}", file=sys.stderr)
                        return 1
                report(snapshot, body)
            if args.once:
                return 0
            await asyncio.sleep(interval)


def report(snapshot: dict, result: dict) -> None:
    stamp = snapshot["timestamp"]
    flagged = [s for s in result["services"] if s["is_anomaly"]]
    if result["warming_up"]:
        status = "warming up"
    elif flagged:
        names = ", ".join(f"{s['name']} ({s['anomaly_score']:.2f})" for s in flagged)
        causes = ", ".join(rc["service"] for rc in result["root_causes"]) or "unknown"
        status = f"{result['severity'].upper()}: {names}; likely root cause: {causes}"
    else:
        status = "ok"
    trained = "" if result["model_trained"] else " [untrained model]"
    print(f"{stamp}  {len(result['services'])} services  {status}{trained}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prometheus", help="Prometheus URL (overrides config/PROMETHEUS_URL)")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="DOS API base URL")
    parser.add_argument("--config", help="config.yaml with a prometheus_source section")
    parser.add_argument("--interval", type=int, help="seconds between snapshots")
    parser.add_argument("--once", action="store_true", help="send one snapshot and exit")
    parser.add_argument("--dry-run", action="store_true", help="print snapshots, don't send")
    sys.exit(asyncio.run(watch(parser.parse_args())))


if __name__ == "__main__":
    main()
