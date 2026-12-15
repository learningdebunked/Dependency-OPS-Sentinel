"""
RootBench command line.

    python -m dos_sentinel.bench list
    python -m dos_sentinel.bench run                       # DOS + baselines on the built-in suite
    python -m dos_sentinel.bench run --adapter z-score --scenarios my_scenarios/
    python -m dos_sentinel.bench run --rcaeval data/RE1 --edges ob_edges.json
    python -m dos_sentinel.bench run --adapter http --url http://localhost:8000
"""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from .adapters import DOSAdapter, HTTPAdapter, RandomBaseline, ZScoreBaseline
from .report import markdown, to_json
from .runner import run, scenario_case
from .scenario import load_suite


def _adapters(args):
    names = args.adapter or ["dos", "dos-calibrated", "z-score", "random"]
    adapters = []
    for name in names:
        if name in ("dos", "dos-calibrated"):
            if not Path(args.checkpoint).is_file() and not args.adapter:
                print(f"(skipping {name}: no model at {args.checkpoint})", file=sys.stderr)
                continue
            adapters.append(DOSAdapter(args.checkpoint, calibrate=name == "dos-calibrated"))
        elif name == "z-score":
            adapters.append(ZScoreBaseline())
        elif name == "random":
            adapters.append(RandomBaseline())
        elif name == "http":
            adapters.append(HTTPAdapter(args.url, api_key=os.environ.get("AUTH_API_KEY")))
        else:
            raise SystemExit(f"unknown adapter {name}")
    return adapters


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dos_sentinel.bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list the built-in scenarios")

    run_p = sub.add_parser("run", help="run adapters on scenarios and/or RCAEval cases")
    run_p.add_argument(
        "--adapter",
        action="append",
        choices=["dos", "dos-calibrated", "z-score", "random", "http"],
        help="repeat to compare several (default: dos, dos-calibrated, z-score, random)",
    )
    run_p.add_argument("--scenarios", help="a scenario file or folder (default: built-in suite)")
    run_p.add_argument("--no-scenarios", action="store_true", help="skip simulated scenarios")
    run_p.add_argument(
        "--repeat", type=int, default=1, help="run each scenario with this many seeds (default 1)"
    )
    run_p.add_argument("--rcaeval", help="folder with downloaded RCAEval cases")
    run_p.add_argument("--edges", help="JSON list of [caller, dependency] for RCAEval cases")
    run_p.add_argument("--limit", type=int, help="at most this many RCAEval cases")
    run_p.add_argument("--checkpoint", default="models/anomaly_detection.pt")
    run_p.add_argument("--url", default="http://localhost:8000", help="for --adapter http")
    run_p.add_argument("--json", help="write full results here")
    run_p.add_argument("--markdown", help="write the report here")
    run_p.add_argument("--quiet", action="store_true")

    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # reports use ✅/❌, which cp1252 consoles can't show
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if args.command == "list":
        for s in load_suite():
            print(f"{s.name:<40} {s.expected.fault_type:<16} {s.expected.root_cause}")
        return 0

    cases = []
    if not args.no_scenarios:
        for scenario in load_suite(args.scenarios):
            for i in range(args.repeat):
                variant = replace(scenario, seed=scenario.seed + 1000 * i)
                if args.repeat > 1:
                    variant.name = f"{scenario.name}#{i + 1}"
                cases.append(scenario_case(variant))
    if args.rcaeval:
        from .rcaeval import load_cases

        edges = [tuple(e) for e in json.loads(Path(args.edges).read_text())] if args.edges else None
        rca_cases, skipped = load_cases(args.rcaeval, edges=edges, limit=args.limit)
        print(f"RCAEval: {len(rca_cases)} cases loaded, {skipped} skipped", file=sys.stderr)
        cases += rca_cases
    if not cases:
        raise SystemExit("no cases to run")

    adapters = _adapters(args)
    results = run(
        adapters, cases, progress=None if args.quiet else lambda m: print(m, file=sys.stderr)
    )

    report = markdown(results)
    print(report)
    if args.markdown:
        Path(args.markdown).write_text(report, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(to_json(results), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
