"""Compute the paired query bootstrap intervals shown in Supplementary Table S4."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .reproduction import write_csv

METHODS = ("equal", "graphcouple_equal")


def paired_intervals(run_dir, draws):
    cohorts = defaultdict(lambda: defaultdict(dict))
    with (run_dir / "query_metrics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "pair" and row["method"] in METHODS:
                group = row["id"], row["domain"], row["setting"]
                cohorts[group][row["method"]][row["row"]] = row["map_at_r"]

    for (pair, domain, setting), methods in sorted(cohorts.items()):
        baseline, candidate = (methods[method] for method in METHODS)
        if not baseline or baseline.keys() != candidate.keys():
            raise ValueError(f"Unpaired query metrics for {pair}/{domain}/{setting}")
        delta = np.array([candidate[i] - baseline[i] for i in sorted(baseline)])
        means = np.empty(draws)
        rng = np.random.default_rng(0)
        for start in range(0, draws, 200):
            end = min(start + 200, draws)
            sample = rng.integers(0, len(delta), size=(end - start, len(delta)))
            means[start:end] = delta[sample].mean(axis=1)
        lo, hi = np.quantile(means, (0.025, 0.975))
        yield {
            "pair": pair, "domain": domain, "setting": setting,
            "n_queries": len(delta), "draws": draws,
            "delta_pp": 100 * delta.mean(), "ci_low_pp": 100 * lo, "ci_high_pp": 100 * hi,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory produced by the paper replay")
    parser.add_argument("--bootstrap", type=int, default=10000,
                        help="Resamples per group (paper: 10000)")
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    rows = list(paired_intervals(args.run, args.bootstrap))
    if not rows:
        parser.error("The run contains no paired query results")
    output = args.run / "table_s4_intervals.csv"
    write_csv(output, rows)
    print(f"Wrote {len(rows)} interval rows to {output}")


if __name__ == "__main__":
    main()
