#!/usr/bin/env python3
"""Collect accuracy / throughput / tokens-per-step from lm_eval result JSONs.

The LLaDA wrapper merges its generation stats into the aggregated lm_eval results
under ``llada_inference_stats``; this script walks an output directory, picks the
newest ``results_*.json`` per run, and prints one row per run.

Usage:
    python scripts/summarize_results.py evals_results/LLaDA-1.5
    python scripts/summarize_results.py evals_results/LLaDA-1.5 --csv out.csv
"""

import argparse
import csv
import json
import os
from pathlib import Path


def _find_result_files(root: Path):
    """Newest results_*.json per containing directory, ordered by run name."""
    by_dir: dict[Path, Path] = {}
    for path in root.rglob("results_*.json"):
        cur = by_dir.get(path.parent)
        if cur is None or path.stat().st_mtime > cur.stat().st_mtime:
            by_dir[path.parent] = path
    return [by_dir[d] for d in sorted(by_dir)]


def _run_name(path: Path, root: Path) -> str:
    # <root>/<run_tag>/<model__sanitized>/results_<ts>.json  ->  <run_tag>
    rel = path.relative_to(root).parts
    return rel[0] if len(rel) > 1 else path.parent.name


def _accuracy(task_results: dict):
    """Prefer math_verify (the modified GSM8K metric), fall back to exact_match."""
    for key in ("math_verify,none", "exact_match,none"):
        if key in task_results:
            return key.split(",")[0], task_results[key]
    for key, val in task_results.items():
        if isinstance(val, (int, float)) and not key.endswith("_stderr,none"):
            return key.split(",")[0], val
    return None, None


def collect(root: Path):
    rows = []
    for path in _find_result_files(root):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        stats = (data.get("llada_inference_stats") or {}).get("summary", {})
        for task, task_results in (data.get("results") or {}).items():
            metric, acc = _accuracy(task_results)
            rows.append(
                {
                    "run": _run_name(path, root),
                    "task": task,
                    "metric": metric,
                    "accuracy (%)": round(acc * 100, 2) if acc is not None else None,
                    "throughput (tok/s)": round(stats["Avg TPS"], 2) if "Avg TPS" in stats else None,
                    "tokens/step": round(stats["Avg TPF"], 3) if "Avg TPF" in stats else None,
                    "total NFE": stats.get("Total NFE"),
                    "total gen tokens": stats.get("Total Gen Tokens"),
                    "total time (s)": round(stats["Total Time (s)"], 1) if "Total Time (s)" in stats else None,
                    "peak mem (MB)": round(stats["GPU Peak Mem (MB)"]) if "GPU Peak Mem (MB)" in stats else None,
                }
            )
    return rows


def print_table(rows):
    if not rows:
        print("No results_*.json found.")
        return
    cols = list(rows[0])
    widths = [
        max(len(c), *(len("" if r[c] is None else str(r[c])) for r in rows))
        for c in cols
    ]
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    print("|" + "|".join(f" {c.ljust(w)} " for c, w in zip(cols, widths)) + "|")
    print(sep)
    for r in rows:
        print(
            "|"
            + "|".join(
                f" {('' if r[c] is None else str(r[c])).ljust(w)} "
                for c, w in zip(cols, widths)
            )
            + "|"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", help="directory containing lm_eval output (e.g. evals_results/LLaDA-1.5)")
    parser.add_argument("--csv", help="also write the table to this CSV file")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")

    rows = collect(root)
    print_table(rows)

    if args.csv and rows:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
