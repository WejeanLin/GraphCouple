"""Verify both paper tables from checked-in CSVs."""
import csv
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    mapping = {x["pair_key"]: x["pair_id"] for x in read("data/metadata/pairs.csv")}
    pairs = sorted(mapping.values())
    if len(pairs) != 15:
        raise AssertionError(f"Expected 15 pairs, found {len(pairs)}")
    scopes = {"eccv": "Ext-COCO", "pb-cn": "PB-CN", "pb-en": "PB-EN"}
    rrf = {
        (mapping[x["pair_key"]], scopes[x["scope"]]): x
        for x in read("data/results/rrf_reference.csv")
    }
    gt = {
        (x["pair"], x["setting"], x["weight"], x["metric"]): x
        for x in read("data/results/gt_cells.csv")
    }
    comparisons = [
        ("equal_minus_rrf", "equal", "rrf"),
        ("a75_minus_equal", "a75", "equal"),
        ("graphcouple_equal_minus_equal", "graphcouple_equal", "equal"),
        ("graphcouple_a75_minus_a75", "graphcouple_a75", "a75"),
    ]
    expected = read("data/results/table2.csv")
    output = []
    for scope in scopes.values():
        arms = {
            "rrf": [100 * float(rrf[p, scope]["map_at_r"]) for p in pairs],
        }
        for arm, w, field in (
            ("equal", "0.5", "baseline"), ("a75", "0.75", "baseline"),
            ("graphcouple_equal", "0.5", "candidate"), ("graphcouple_a75", "0.75", "candidate"),
        ):
            arms[arm] = [float(gt[p, scope, w, "map_at_r"][field]) for p in pairs]
        for name, values in arms.items():
            output.append(dict(setting=scope, row=name, value=f"{mean(values):.2f}", improved=""))
        for name, target, base in comparisons:
            changes = [a - b for a, b in zip(arms[target], arms[base])]
            output.append(dict(setting=scope, row=name, value=f"{mean(changes):+.2f}",
                               improved=str(sum(d > 0 for d in changes))))
        for metric in ("recall_at_20", "hit_at_5"):
            cells = [gt[p, scope, "0.5", metric] for p in pairs]
            change = mean(float(cell["candidate"]) - float(cell["baseline"]) for cell in cells)
            output.append(dict(setting=scope, row=f"{metric}_graphcouple_equal_minus_equal",
                               value=f"{change:+.2f}", improved=""))
    if output != expected:
        raise AssertionError("Table 2 differs from the checked-in aggregate results")

    expected = read("data/results/table1_pairs.csv")
    for row in expected:
        pair, scope, metric = (row[key] for key in ("pair", "setting", "metric"))
        cell = gt[pair, scope, "0.5", metric]
        a = float(cell["baseline"])
        r = 100 * float(rrf[pair, scope][metric])
        g = float(cell["candidate"])
        actual = tuple(f"{value:.2f}" for value in (a, r, g))
        if actual != tuple(row[key] for key in ("equal", "rrf", "graphcouple")):
            raise AssertionError(row)
    if len(expected) != 21:
        raise AssertionError(f"Expected 21 pair rows, found {len(expected)}")
    singles = {(r["model"], scopes[r["scope"]]): r for r in read("data/results/singles.csv")}
    count = 0
    for row in read("data/results/table1_singles.csv"):
        reference = singles[row["model"], row["setting"]]
        if row["loaded_parameters"] != reference["parameters"]:
            raise AssertionError(row)
        for metric in ("map_at_r", "recall_at_20", "ndcg_at_20"):
            if row[metric]:
                if f"{100 * float(reference[metric]):.2f}" != row[metric]:
                    raise AssertionError(row)
                count += 1
    if count != 77:
        raise AssertionError(f"Expected 77 single-model cells, found {count}")
    print("Verified all 140 quality cells in Table 1 and all 45 entries in Table 2.")


if __name__ == "__main__":
    main()
