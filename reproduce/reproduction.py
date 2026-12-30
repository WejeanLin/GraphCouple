"""Recompute metrics and paper tables from aligned encoder score caches."""
import argparse
import csv
import json
import platform
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .cache import DOMAINS, LABEL_FILES, align, evaluation_queries, read_encoder, read_labels, sha256
from graphcouple.core import Settings, _graphcouple_prepared, _prepare_gallery, avg_scores, rrf_scores
from graphcouple.metrics import _metrics_for_order
from .preflight import check_cache

SCOPES = {"eccv": "Ext-COCO", "pb-cn": "PB-CN", "pb-en": "PB-EN"}
ARMS = ("rrf", "equal", "a75", "graphcouple_equal", "graphcouple_a75")
CONTRASTS = (
    ("equal_minus_rrf", "equal", "rrf"),
    ("a75_minus_equal", "a75", "equal"),
    ("graphcouple_equal_minus_equal", "graphcouple_equal", "equal"),
    ("graphcouple_a75_minus_a75", "graphcouple_a75", "a75"),
)
SINGLE_DISPLAY = ("S02", "S07", "S10", "S08", "S09", "S14", "S16", "B03", "B09", "B07", "B08")
ALBUMS = DOMAINS[1:]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stable_order(values):
    return np.argsort(-values, kind="stable")


def _paper_order(values, ids):
    return np.lexsort((ids, -values))


def _truth_metrics(order, truth):
    return _metrics_for_order(order, truth)


def _mean_row(rows):
    return {k: mean(x[k] for x in rows) for k in rows[0]}


def _collect(groups, kind, item, domain, scope, arm, metrics):
    if metrics is not None:
        groups[kind, item, scope, domain, arm].append(metrics)


def _summarize(groups):
    domain_means = {k: _mean_row(v) for k, v in groups.items()}
    summary = {}
    for kind, item, scope, _, arm in domain_means:
        domains = (DOMAINS[0],) if scope == SCOPES["eccv"] else ALBUMS
        keys = [(kind, item, scope, d, arm) for d in domains]
        if all(k in domain_means for k in keys):
            summary[kind, item, scope, arm] = _mean_row([domain_means[k] for k in keys])
    return domain_means, summary


def _rows_for_rankings(a, b, gallery, ids, settings):
    scores = (
        ("rrf", rrf_scores(a, b)),
        ("equal", avg_scores(a, b)),
        ("a75", avg_scores(a, b, 0.75)),
        ("graphcouple_equal", _graphcouple_prepared(a, b, gallery, 0.5, settings)),
        ("graphcouple_a75", _graphcouple_prepared(a, b, gallery, 0.75, settings)),
    )
    for arm, value in scores:
        yield arm, stable_order(value) if arm == "rrf" else _paper_order(value, ids)


def _metric_cells(summary):
    for (kind, item, scope, arm), values in sorted(summary.items()):
        yield {"kind": kind, "id": item, "setting": scope, "method": arm, **values}


def _paper_tables(summary, pair_ids, models, pairs):
    t1, t1_singles, t2 = [], [], []
    for p in ("P08", "P01", "P03"):
        for scope in SCOPES.values():
            keys = [("pair", p, scope, a) for a in ("equal", "rrf", "graphcouple_equal")]
            if not all(k in summary for k in keys):
                continue
            for m in ("map_at_r", "recall_at_20", "ndcg_at_20"):
                if m == "ndcg_at_20" and scope != "PB-EN":
                    continue
                values = [f"{100 * summary[k][m]:.2f}" for k in keys]
                t1.append(dict(zip(("pair", "setting", "metric", "equal", "rrf", "graphcouple"),
                                   (p, scope, m, *values), strict=True)))
    for model in SINGLE_DISPLAY:
        for scope in SCOPES.values():
            entry = summary.get(("single", model, scope, "single"))
            if entry:
                row = {"model": model, "setting": scope,
                       "loaded_parameters": str(models.get(model, {}).get("loaded_parameters", ""))}
                for m in ("map_at_r", "recall_at_20", "ndcg_at_20"):
                    row[m] = f"{100 * entry[m]:.2f}" if m != "ndcg_at_20" or scope == "PB-EN" else ""
                t1_singles.append(row)
    if set(pair_ids) == set(pairs):
        for scope in SCOPES.values():
            if not all(("pair", p, scope, a) in summary for p in pair_ids for a in ARMS):
                continue
            values = {
                arm: [100 * summary["pair", p, scope, arm]["map_at_r"] for p in pair_ids]
                for arm in ARMS
            }
            for arm, score in values.items():
                t2.append({"setting": scope, "row": arm, "value": f"{mean(score):.2f}", "improved": ""})
            for name, target, base in CONTRASTS:
                diffs = [a - b for a, b in zip(values[target], values[base], strict=True)]
                t2.append({"setting": scope, "row": name, "value": f"{mean(diffs):+.2f}",
                           "improved": str(sum(d > 0 for d in diffs))})
            for metric in ("recall_at_20", "hit_at_5"):
                diffs = [
                    summary["pair", p, scope, "graphcouple_equal"][metric]
                    - summary["pair", p, scope, "equal"][metric]
                    for p in pair_ids
                ]
                t2.append({
                    "setting": scope, "row": f"{metric}_graphcouple_equal_minus_equal",
                    "value": f"{100 * mean(diffs):+.2f}", "improved": "",
                })
    return t1, t1_singles, t2


def _expected_metrics(paper_data, pairs, singles):
    expected = {}
    pair_ids = {r["pair_key"]: r["pair_id"] for r in pairs.values()}
    for row in read_csv(paper_data / "results/gt_cells.csv"):
        pair, scope, w, m = (row[k] for k in ("pair", "setting", "weight", "metric"))
        direct, graph = ("equal", "graphcouple_equal") if w == "0.5" else ("a75", "graphcouple_a75")
        expected["pair", pair, scope, direct, m] = float(row["baseline"]) / 100
        expected["pair", pair, scope, graph, m] = float(row["candidate"]) / 100
    for row in read_csv(paper_data / "results/rrf_reference.csv"):
        key = ("pair", pair_ids[row["pair_key"]], SCOPES[row["scope"]], "rrf")
        expected.update({(*key, m): float(row[m]) for m in row if m in METRIC_NAMES and row[m]})
    for row in singles:
        key = ("single", row["model"], SCOPES[row["scope"]], "single")
        expected.update({(*key, m): float(row[m]) for m in row if m in METRIC_NAMES and row[m]})
    return expected


METRIC_NAMES = {"map_at_r", "r_precision"} | {
    f"{m}_at_{k}" for m in ("recall", "hit", "ndcg") for k in (1, 5, 10, 20, 30, 50)
}


def check_archive(summary, paper_data, pairs, singles, tolerance=1e-8):
    expected = _expected_metrics(paper_data, pairs, singles)
    matches = 0
    discrepancies = []
    max_error = 0.0
    for key, values in summary.items():
        for m, value in values.items():
            ref = expected.get((*key, m))
            if ref is None:
                continue
            matches += 1
            error = abs(value - ref)
            max_error = max(error, max_error)
            if error > tolerance:
                discrepancies.append({"cell": [*key, m], "expected": ref, "actual": value})
    return {"metric_cells_checked": matches, "absolute_tolerance": tolerance,
            "max_error": max_error, "discrepancies": discrepancies}


def _check_table(actual, expected_path, columns):
    reference = {tuple(row[k] for k in columns): row for row in read_csv(expected_path)}
    return [
        {"actual": row, "expected": reference[tuple(row[k] for k in columns)]}
        for row in actual if row != reference[tuple(row[k] for k in columns)]
    ]


def _coverage(summary, pairs, models, t1, s1, t2, paper_data):
    expected_settings = set(SCOPES.values())

    def score_scope(kind, identifiers):
        methods = ARMS if kind == "pair" else ("single",)
        complete = {
            id_: [s for s in SCOPES.values() if all((kind, id_, s, arm) in summary for arm in methods)]
            for id_ in sorted(identifiers)
        }
        return {
            "entities_with_results": sum(bool(v) for v in complete.values()),
            "fully_recomputed_entities": sum(set(v) == expected_settings for v in complete.values()),
            "expected_entities": len(identifiers),
            "entity_settings_recomputed": sum(len(v) for v in complete.values()),
            "entity_settings_expected": len(identifiers) * len(expected_settings),
            "missing_settings": {k: sorted(expected_settings - set(v)) for k, v in complete.items()
                                 if set(v) != expected_settings},
        }

    def singles_cells(rows):
        return sum(sum(bool(row[m]) for m in ("map_at_r", "recall_at_20", "ndcg_at_20")) for row in rows)

    def table2_entries(rows):
        return sum(1 + bool(row["improved"]) for row in rows)

    expected_pair_rows = read_csv(paper_data / "results/table1_pairs.csv")
    expected_single_rows = read_csv(paper_data / "results/table1_singles.csv")
    expected_table2_rows = read_csv(paper_data / "results/table2.csv")
    counts = {
        "table1_pair_quality_cells": (3 * len(t1), 3 * len(expected_pair_rows)),
        "table1_single_quality_cells": (singles_cells(s1), singles_cells(expected_single_rows)),
        "table2_entries": (table2_entries(t2), table2_entries(expected_table2_rows)),
    }
    return {
        "scope": "main_tables",
        "status": "full_main_tables" if all(done == total for done, total in counts.values())
                  else "partial_main_tables",
        "expected_settings": list(SCOPES.values()),
        "pairs": score_scope("pair", set(pairs)),
        "single_encoders": score_scope("single", set(models)),
        "tables": {k: {"recomputed": done, "expected": total} for k, (done, total) in counts.items()},
    }

def _load_protocol(paper_data):
    pairs = {r["pair_id"]: r for r in read_csv(paper_data / "metadata/pairs.csv")}
    models = {r["id"]: r for r in json.loads(
        (paper_data / "metadata/encoders.json").read_text(encoding="utf-8")
    )}
    return pairs, models


def verify_run(output, paper_data):
    """Check newly generated output against the frozen tables."""
    pairs, models = _load_protocol(paper_data)
    archive = read_csv(paper_data / "results/singles.csv")
    summary = {
        (r["kind"], r["id"], r["setting"], r["method"]): {
            k: float(v) for k, v in r.items() if k in METRIC_NAMES and v
        }
        for r in read_csv(output / "aggregate.csv")
    }

    def table(name):
        path = output / (name + ".csv")
        return read_csv(path) if path.is_file() else []

    t1, s1, t2 = (table(name) for name in ("table1_pairs", "table1_singles", "table2"))
    report = check_archive(summary, paper_data, pairs, archive)
    report["table1_pair_metric_cells_checked"] = 3 * len(t1)
    report["table1_single_metric_cells_checked"] = sum(
        sum(bool(row[m]) for m in ("map_at_r", "recall_at_20", "ndcg_at_20")) for row in s1
    )
    report["table2_rows_checked"] = len(t2)
    report["coverage"] = _coverage(summary, pairs, models, t1, s1, t2, paper_data)
    report["table_differences"] = (
        _check_table(t1, paper_data / "results/table1_pairs.csv", ("pair", "setting", "metric"))
        + _check_table(s1, paper_data / "results/table1_singles.csv", ("model", "setting"))
        + _check_table(t2, paper_data / "results/table2.csv", ("setting", "row"))
    )
    passed = bool(report["metric_cells_checked"]) and not (report["discrepancies"] or report["table_differences"])
    report["status"] = "passed_selected_scope" if passed else "failed"
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise ValueError(f"Archive parity failed; see {output / 'verification.json'}")
    print(f"Archive parity: {report['coverage']['status']}", flush=True)
    return report


def check_main(argv=None):
    parser = argparse.ArgumentParser(description="Compare a completed replay to paper results.")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--paper-data", default=Path("data"), type=Path)
    args = parser.parse_args(argv)
    verify_run(args.run, args.paper_data)


def run(cache, output, paper_data, *, pair_ids=None, single_ids=(), domains=DOMAINS,
        write_rankings=False, verify=False, hash_inputs=False,
        scores_from_index=False, emit_paper_tables=True):
    if any(output.resolve().is_relative_to(p.resolve()) for p in (cache, paper_data)):
        raise ValueError("Choose a fresh output directory outside the input cache and paper-data root")
    pairs, models = _load_protocol(paper_data)
    pair_ids = sorted(pairs) if pair_ids is None else tuple(pair_ids)
    settings = Settings()
    refs = read_labels(cache, domains)
    output.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    inputs = set()
    with (output / "query_metrics.jsonl").open("w", encoding="utf-8") as stream:
        for domain in domains:
            # Release the previous album's memory maps before moving to the next one.
            paired_models = {pairs[p][k] for p in pair_ids for k in ("model_a_id", "model_b_id")}
            encoders = {}
            for m in sorted(paired_models | set(single_ids)):
                encoders[m] = read_encoder(cache, domain, m, vectors=m in paired_models,
                                           scores_from_index=scores_from_index)
                inputs.update(encoders[m].inputs)
            for p in pair_ids:
                a, b = (encoders[pairs[p][key]] for key in ("model_a_id", "model_b_id"))
                align(a, b)
                ids = np.asarray(a.image_ids)
                gallery = _prepare_gallery(a.images, b.images, len(ids))
                saved = defaultdict(list)
                saved_rows = []
                for i, query_id, scope, within, full in evaluation_queries(a, refs, domain):
                    if b.queries[i].get("status", "ok") != "ok":
                        raise ValueError(f"Failed B-side score {p}/{domain}/{i}")
                    x = np.asarray(a.scores[i], dtype=np.float64)
                    y = np.asarray(b.scores[i], dtype=np.float64)
                    if not np.isfinite(x).all() or not np.isfinite(y).all():
                        raise ValueError(f"Nonfinite score {p}/{domain}/{i}")
                    for arm, order in _rows_for_rankings(x, y, gallery, ids, settings):
                        truth = within if arm in ARMS[1:] else full
                        values = _truth_metrics(order, truth)
                        _collect(groups, "pair", p, domain, scope, arm, values)
                        if values is not None:
                            stream.write(json.dumps({"kind": "pair", "id": p, "row": i,
                                                     "query_id": query_id, "domain": domain,
                                                     "setting": scope, "method": arm, **values}) + "\n")
                        if write_rankings:
                            saved[arm].append(order.astype(np.int32))
                    if write_rankings:
                        saved_rows.append(i)
                if write_rankings and saved_rows:
                    folder = output / "rankings" / domain / p
                    folder.mkdir(parents=True)
                    np.save(folder / "score_rows.npy", np.array(saved_rows))
                    for arm, orders in saved.items():
                        np.save(folder / (arm.replace(":", "__") + ".npy"), np.stack(orders))
                print(f"Scored {domain} {p}", flush=True)
            for model in single_ids:
                a = encoders[model]
                ids = np.asarray(a.image_ids)
                for i, query_id, scope, _, truth in evaluation_queries(a, refs, domain):
                    order = stable_order(a.scores[i])
                    values = _truth_metrics(order, truth)
                    _collect(groups, "single", model, domain, scope, "single", values)
                    if values is not None:
                        stream.write(json.dumps({"kind": "single", "id": model, "row": i,
                                                 "query_id": query_id, "domain": domain,
                                                 "setting": scope, "method": "single", **values}) + "\n")
            encoders.clear()
    domain_means, summary = _summarize(groups)
    if not summary:
        raise ValueError("No scoreable paper settings; PhotoBench needs all three albums")
    write_csv(output / "aggregate.csv", list(_metric_cells(summary)))
    write_csv(output / "album_scores.csv", [
        {"kind": kind, "id": item, "setting": scope, "domain": domain, "method": arm,
         "n_queries": len(groups[kind, item, scope, domain, arm]), **values}
        for (kind, item, scope, domain, arm), values in sorted(domain_means.items())
    ])
    if emit_paper_tables:
        t1, s1, t2 = _paper_tables(summary, pair_ids, models, pairs)
        write_csv(output / "table1_pairs.csv", t1)
        write_csv(output / "table1_singles.csv", s1)
        write_csv(output / "table2.csv", t2)
    manifest = {
        "python": platform.python_version(), "numpy": np.__version__,
        "domains": list(domains), "pairs": list(pair_ids), "singles": list(single_ids),
        "parameters": vars(settings), "photo_bench_aggregation": "equal_albums",
        "score_source": "indexed_vectors" if scores_from_index else "saved_scores",
    }
    if hash_inputs:
        inputs.update(cache / name for name, supported in LABEL_FILES.items()
                      if set(domains).intersection(supported) and (cache / name).is_file())
        manifest["inputs_sha256"] = {str(path): sha256(path) for path in sorted(inputs)}
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if verify:
        verify_run(output, paper_data)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="Official or prepared cache root")
    parser.add_argument("--paper-data", default=Path("data"), type=Path)
    parser.add_argument("--output", type=Path, help="New result directory for a replay")
    parser.add_argument("--check-cache", action="store_true",
                        help="Inspect selected cache inputs without ranking or creating results")
    parser.add_argument("--pair", action="append", help="Repeat to select pairs; default all")
    parser.add_argument("--domain", choices=DOMAINS, action="append")
    parser.add_argument("--singles", choices=("all", "table1", "none"), default="all")
    parser.add_argument("--write-rankings", action="store_true")
    parser.add_argument("--hash-inputs", action="store_true")
    parser.add_argument("--scores-from-index", action="store_true",
                        help="Score existing image and query vectors; ignore any scores.npy")
    parser.add_argument("--verify", action="store_true",
                        help="Run the separate result checker after producing fresh results")
    args = parser.parse_args(argv)
    pairs, models = _load_protocol(args.paper_data)
    if args.singles == "all":
        single_ids = sorted(models)
    else:
        single_ids = SINGLE_DISPLAY if args.singles == "table1" else ()
    pair_ids = args.pair if args.pair is not None else sorted(pairs)
    if set(pair_ids) - pairs.keys():
        parser.error(f"Unknown pair ID(s): {', '.join(sorted(set(pair_ids) - pairs.keys()))}")
    domains = args.domain or DOMAINS
    if len(set(pair_ids)) != len(pair_ids) or len(set(domains)) != len(domains):
        parser.error("Pair and domain selections must not be repeated")
    if args.check_cache:
        try:
            report = check_cache(args.cache, pairs, pair_ids, single_ids, domains,
                                 hash_inputs=args.hash_inputs, scores_from_index=args.scores_from_index)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.exit(2, f"Cache preflight failed: {exc}\n")
        print(json.dumps(report, indent=2))
        return
    if args.output is None:
        parser.error("--output is required for a replay; use --check-cache for a read-only preflight")
    output = run(args.cache, args.output, args.paper_data, pair_ids=pair_ids,
                 single_ids=single_ids, domains=domains, write_rankings=args.write_rankings,
                 verify=args.verify, hash_inputs=args.hash_inputs,
                 scores_from_index=args.scores_from_index)
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
