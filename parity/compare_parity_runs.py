"""
Compare per-step metrics of runs that consume identical data: the SFT pair and the RL replay test.

    python parity/compare_parity_runs.py --metric train/loss [--context rollout/total_lengths] \
        megatron=LOG pithtrain-1=LOG pithtrain-2=LOG [--json out.json]

A run is one or more logs, later lines winning, and every two runs on the command line form a pair.
For each pair, over the steps both logged: mean, median and max absolute delta, the mean relative
delta |a - b| / |a|, the delta at step 0, and the first- and last-quartile mean deltas with their
ratio, the divergence. A systematic fault grows with the step count and noise does not. Same-backend
pairs are the run-to-run floor a cross-backend pair is read against. The --context metrics are
averaged per run, for example rollout/total_lengths to confirm the runs consumed the same tokens.
"""

import argparse
import ast
import itertools
import json
import re
import statistics
from pathlib import Path

LINE = re.compile(r"(rollout|step) (\d+): (\{.*\})\s*$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def load(paths: list[Path]) -> dict[int, dict]:
    """
    Return {step: merged rollout and step metrics} from the logs of one run.
    """
    values = {}
    for path in paths:
        for raw in path.read_text(errors="replace").splitlines():
            if (match := LINE.search(ANSI.sub("", raw))) is None:
                continue
            try:
                metrics = ast.literal_eval(match.group(3))
            except (ValueError, SyntaxError):
                continue
            values.setdefault(int(match.group(2)), {}).update(metrics)
    return values


def compare(a: dict[int, dict], b: dict[int, dict], metric: str) -> dict:
    """
    Return the delta statistics of one metric over the steps both runs logged.
    """
    steps = sorted(s for s in set(a) & set(b) if metric in a[s] and metric in b[s])
    deltas = [abs(a[s][metric] - b[s][metric]) for s in steps]
    relative = [abs(a[s][metric] - b[s][metric]) / abs(a[s][metric]) for s in steps if a[s][metric]]
    quartile = max(1, len(deltas) // 4)
    first, last = statistics.mean(deltas[:quartile]), statistics.mean(deltas[-quartile:])
    return {
        "steps": len(steps),
        "mean_abs": statistics.mean(deltas),
        "median_abs": statistics.median(deltas),
        "max_abs": max(deltas),
        "mean_rel": statistics.mean(relative) if relative else None,
        "step0_abs": deltas[0] if steps[0] == 0 else None,
        "first_quartile_mean": first,
        "last_quartile_mean": last,
        "divergence": last / first if first else None,
    }


def fmt(value: float | None, spec: str = "{:.3e}") -> str:
    """
    Format a table cell, with a dash for a missing value.
    """
    return "–" if value is None else spec.format(value)


def main() -> None:
    """
    Load every run named on the command line and print the pairwise deltas as Markdown.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="NAME=LOG[,LOG...]")
    parser.add_argument("--metric", action="append", required=True)
    parser.add_argument("--context", action="append", default=[])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    runs = {}
    for spec in args.runs:
        name, logs = spec.split("=", 1)
        runs[name] = load([Path(log) for log in logs.split(",")])

    out = {"runs": {}, "pairs": {}}
    for name, values in runs.items():
        summary = {"steps": len(values)}
        for key in args.metric + args.context:
            series = [v[key] for v in values.values() if key in v]
            summary[key] = statistics.mean(series) if series else None
        out["runs"][name] = summary
        print(
            f"# {name}: "
            + ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in summary.items())
        )
    for metric in args.metric:
        print(f"\n## {metric}\n")
        print(
            "| pair | steps | mean \\|Δ\\| | median | max | mean relative | step 0 "
            "| first quartile | last quartile | divergence |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for x, y in itertools.combinations(runs, 2):
            c = out["pairs"][f"{metric} {x} vs {y}"] = compare(runs[x], runs[y], metric)
            cells = [
                str(c["steps"]),
                fmt(c["mean_abs"]),
                fmt(c["median_abs"]),
                fmt(c["max_abs"]),
                fmt(c["mean_rel"], "{:.3%}"),
                fmt(c["step0_abs"]),
                fmt(c["first_quartile_mean"]),
                fmt(c["last_quartile_mean"]),
                fmt(c["divergence"], "{:.2f}x"),
            ]
            print(f"| {x} vs {y} | " + " | ".join(cells) + " |")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
