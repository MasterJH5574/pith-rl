"""
Compare RL runs from their logs: training reward, in-run evals, step time and async health.

    python parity/compare_rl_runs.py NAME=LOG[,LOG...] [NAME=LOG...] [--max-step 63] [--json out.json]

A run preempted and resumed spans several logs; pass them in order, and later lines win. Both
backends print `<kind> <rollout_id>: {...}` lines for kind in eval, rollout, step and perf, and their
timestamps give the wall-clock time per step. Only consecutive steps within one log are timed, so a
preemption, a restart or a re-run step never enters a step time, and the steady-state time leaves
out intervals that hold an eval or a checkpoint save.

The training reward is compared in 8-step windows of 512 graded samples per step; the standard
error comes from the spread of the 8 step means, which also absorbs real drift within a window. An
async batch trained at step k was sampled by policies about staleness/mean steps older, so the
reward is also binned by k - staleness/mean, which compares rewards of the same policies. The
in-run evals draw 8 samples per prompt (standard error about 0.025), so they are listed but cannot
carry a comparison alone; run-qwen3-30B-A3B-eval-aime-pithtrain.sh scores a checkpoint with more.
"""

import argparse
import ast
import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path

LINE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] \S+:\d+ - (eval|rollout|step|perf) (\d+): (\{.*\})\s*$")
SAVE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] timer\.py:\d+ - Timer save_model (start|end)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
STAMP = "%Y-%m-%d %H:%M:%S"
BATCH_SAMPLES = 512
WINDOW = 8
ROW_KEYS = {
    "raw_reward": "rollout/raw_reward",
    "train_time": "perf/train_time",
    "update_weights_time": "perf/update_weights_time",
    "rollout_time": "perf/rollout_time",
    "staleness_mean": "rollout/staleness/mean",
    "staleness_max": "rollout/staleness/max",
    "pg_clipfrac": "train/pg_clipfrac",
    "logprob_abs_diff": "train/train_rollout_logprob_abs_diff",
}


def parse(paths: list[Path], max_step: int | None) -> tuple[dict, dict, list]:
    """
    Read the metric lines and checkpoint saves in the logs of one run.

    Returns {kind: {step: merged metrics}}, {kind: {step: (log, timestamp)}} and the save intervals.
    """
    metrics, stamps, saves, open_save = {}, {}, [], None
    for path in paths:
        for raw in path.read_text(errors="replace").splitlines():
            line = ANSI.sub("", raw)
            if save := SAVE.search(line):
                when = datetime.strptime(save.group(1), STAMP)
                if save.group(2) == "start":
                    open_save = when
                elif open_save is not None:
                    saves.append((open_save, when))
                    open_save = None
                continue
            if (match := LINE.search(line)) is None:
                continue
            stamp, kind, step, payload = match.groups()
            if max_step is not None and int(step) > max_step:
                continue
            try:
                values = ast.literal_eval(payload)
            except (ValueError, SyntaxError):
                continue
            metrics.setdefault(kind, {}).setdefault(int(step), {}).update(values)
            stamps.setdefault(kind, {})[int(step)] = (path, datetime.strptime(stamp, STAMP))
    return metrics, stamps, saves


def summarize(name: str, paths: list[Path], max_step: int | None = None) -> dict:
    """
    Return one run as per-step rows, its in-run AIME 2024 scores and its step timing.
    """
    metrics, stamps, saves = parse(paths, max_step)
    merged = {}
    for kind in ("rollout", "step", "perf"):
        for step, values in metrics.get(kind, {}).items():
            merged.setdefault(step, {}).update(values)
    rows = [
        {"step": step} | {key: values.get(source) for key, source in ROW_KEYS.items()}
        for step, values in sorted(merged.items())
    ]
    evals = {step: m["eval/aime24"] for step, m in metrics.get("eval", {}).items() if "eval/aime24" in m}

    ends = stamps.get("perf", {})
    intervals = {}
    for a, b in zip(sorted(ends), sorted(ends)[1:], strict=False):
        (log_a, end_a), (log_b, end_b) = ends[a], ends[b]
        seconds = (end_b - end_a).total_seconds()
        if b == a + 1 and log_a == log_b and 0 < seconds < 1800:
            intervals[b] = seconds

    def has_save(step: int) -> bool:
        start, end = ends[step - 1][1], ends[step][1]
        return any(start <= a <= end or start <= b <= end for a, b in saves)

    steady = [s for step, s in intervals.items() if step - 1 not in evals and step not in evals and not has_save(step)]
    timing = {
        "step_s_all": statistics.mean(intervals.values()) if intervals else None,
        "step_s_steady": statistics.mean(steady) if steady else None,
    }
    return {"name": name, "logs": [str(p) for p in paths], "rows": rows, "eval_aime24": evals, "timing": timing}


def mean_se(values: list[float]) -> str:
    """
    Format a mean and its standard error, or nothing for fewer than two values.
    """
    if len(values) < 2:
        return ""
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values) / math.sqrt(len(values)):.3f}"


def column(run: dict, key: str, first: int = 0) -> list[float]:
    """
    Return the values of one row key from step first on, skipping steps that did not log it.
    """
    return [row[key] for row in run["rows"] if row.get(key) is not None and row["step"] >= first]


def print_windows(runs: list[dict], title: str, bin_of) -> None:
    """
    Print the reward of every run in 8-step windows of bin_of(row).
    """
    binned = []
    for run in runs:
        bins = {}
        for row in run["rows"]:
            if row.get("raw_reward") is not None:
                bins.setdefault(int(bin_of(row) // WINDOW) * WINDOW, []).append(row["raw_reward"])
        binned.append(bins)
    print(f"### {title}\n")
    print("| steps | " + " | ".join(run["name"] for run in runs) + " |")
    print("| ---: | " + " | ".join(":---:" for _ in runs) + " |")
    for start in sorted(set().union(*binned)):
        print(
            f"| {start}-{start + WINDOW - 1} | " + " | ".join(mean_se(bins.get(start, [])) for bins in binned) + " |"
        )
    print()


def report(runs: list[dict]) -> None:
    """
    Print the comparison tables as Markdown.
    """
    print_windows(runs, "Training reward, mean ± s.e. per 8-step window", lambda row: row["step"])
    for run in runs:
        print(
            f"- {run['name']}: steps 0-63 {mean_se(column(run, 'raw_reward'))}, "
            f"steps 32-63 {mean_se(column(run, 'raw_reward', 32))}"
        )
    print()
    print_windows(
        runs,
        "Training reward by the policy that sampled it",
        lambda row: row["step"] - (row.get("staleness_mean") or 0.0),
    )

    print("### AIME 2024, in-run eval\n")
    print("| after step | " + " | ".join(run["name"] for run in runs) + " |")
    print("| ---: | " + " | ".join(":---:" for _ in runs) + " |")
    for step in sorted(set().union(*(run["eval_aime24"] for run in runs))):
        print(
            f"| {step} | "
            + " | ".join(f"{run['eval_aime24'][step]:.3f}" if step in run["eval_aime24"] else "–" for run in runs)
            + " |"
        )
    print()

    print("### Step time and async health\n")
    print(
        "| run | s/step steady | samples/s steady | s/step all | train s (median) | weight sync s (median) "
        "| batch wait s (mean) | staleness mean, max | pg_clipfrac | train - rollout log-prob |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for run in runs:
        steady, total = run["timing"]["step_s_steady"], run["timing"]["step_s_all"]
        stale, stale_max = column(run, "staleness_mean"), column(run, "staleness_max")
        cells = [
            f"{steady:.1f}" if steady else "",
            f"{BATCH_SAMPLES / steady:.2f}" if steady else "",
            f"{total:.1f}" if total else "",
            f"{statistics.median(column(run, 'train_time', 1)):.1f}" if column(run, "train_time", 1) else "",
            (
                f"{statistics.median(column(run, 'update_weights_time', 1)):.1f}"
                if column(run, "update_weights_time", 1)
                else ""
            ),
            f"{statistics.mean(column(run, 'rollout_time', 1)):.1f}" if column(run, "rollout_time", 1) else "",
            f"{statistics.mean(stale):.2f}, {max(stale_max):g}" if stale else "0",
            f"{statistics.mean(column(run, 'pg_clipfrac')):.4f}" if column(run, "pg_clipfrac") else "",
            f"{statistics.mean(column(run, 'logprob_abs_diff')):.4f}" if column(run, "logprob_abs_diff") else "",
        ]
        print(f"| {run['name']} | " + " | ".join(cells) + " |")


def main() -> None:
    """
    Summarize every run named on the command line and print the comparison.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="NAME=LOG[,LOG...]")
    parser.add_argument("--max-step", type=int, help="drop steps after this one, for a run that went past the window")
    parser.add_argument("--json", type=Path, help="also write the per-run summaries here")
    args = parser.parse_args()
    runs = []
    for spec in args.runs:
        name, logs = spec.split("=", 1)
        runs.append(summarize(name, [Path(log) for log in logs.split(",")], args.max_step))
    report(runs)
    if args.json:
        args.json.write_text(json.dumps(runs, indent=1, default=str))


if __name__ == "__main__":
    main()
