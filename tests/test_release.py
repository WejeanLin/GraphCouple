import csv
import json
import tempfile
import shutil
import unittest
import runpy
from pathlib import Path

import numpy as np

from graphcouple import Settings, avg_scores, graphcouple_scores, ranking_metrics, score_order
from reproduce.cache import CACHE_DIRECTORY, DOMAINS, PREPARATION, sha256
from reproduce.cache_builder import build
from reproduce.preflight import check_cache
from reproduce.raw_smoke import select_raw_inputs
from reproduce.reproduction import METRIC_NAMES, _coverage, read_csv, run, verify_run

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTest(unittest.TestCase):
    def test_hand_scored_ranking(self):
        values = ranking_metrics(np.array([1, 0, 2]), {0, 2}, cutoffs=(1, 2, 3))
        self.assertEqual(values["map_at_r"], 0.25)
        self.assertEqual(values["recall_at_2"], 0.5)
        self.assertEqual(values["hit_at_1"], 0.0)
        self.assertAlmostEqual(values["ndcg_at_3"], (1 / np.log2(3) + 0.5) / (1 + 1 / np.log2(3)))
        self.assertEqual(ranking_metrics(np.arange(3), {0, -1}, full_reference=True)["recall_at_20"], 0.5)
        self.assertIsNone(ranking_metrics(np.arange(3), set()))

    def test_contract(self):
        np.testing.assert_array_equal(score_order([1, 1], image_ids=["z", "a"]), [1, 0])
        np.testing.assert_array_equal(score_order([1, 1]), [0, 1])
        np.testing.assert_array_equal(
            graphcouple_scores([0.4], [0.6], None, None, settings=Settings(enabled=False)),
            avg_scores([0.4], [0.6]),
        )
        self.assertGreater(graphcouple_scores([0.4], [0.6], [[1]], [[1]])[0], 0.75)
        with self.assertRaises(ValueError):
            graphcouple_scores([0.4], [0.6], [[2]], [[1]])
        with self.assertRaises(ValueError):
            avg_scores([np.nan], [0.0])

    def test_quickstart(self):
        runpy.run_module("graphcouple.quickstart", run_name="__main__")

    def test_build_cache_with_encoder_adapter(self):
        class FakeEncoder:
            def encode_images(self, rows):
                return [[1, 0] if row["image_id"] == "a" else [0, 1] for row in rows]

            def encode_queries(self, rows):
                return [[1, 0] for _ in rows]

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            prep = p / "prepared"
            (prep / "runtime").mkdir(parents=True)
            (prep / "evaluation").mkdir()
            (prep / "runtime/gallery-eccv-caption.jsonl").write_text(
                '{"image_id":"a"}\n{"image_id":"b"}\n', encoding="utf-8"
            )
            (prep / "runtime/queries-eccv-caption.jsonl").write_text(
                '{"query_id":"q","language":"en","split":"official"}\n', encoding="utf-8"
            )
            (prep / "evaluation/eccv-answers.jsonl").write_text(
                '{"query_id":"q","relevant_image_ids":["a"]}\n', encoding="utf-8"
            )
            cache = p / "built"
            build(prep, cache, {"S09": {"revision": "fixture"}}, lambda *_: FakeEncoder(),
                  ("S09",), ("eccv-caption",), p / "weights", batch_size=1)
            scores = cache / CACHE_DIRECTORY / "S09/eccv-caption/scores.npy"
            np.testing.assert_array_equal(np.load(scores), [[1, 0]])
            sample_manifest = cache / "sample-manifest.json"
            files = {scores.relative_to(cache).as_posix(): {
                "sha256": sha256(scores), "bytes": scores.stat().st_size,
            }}
            sample_manifest.write_text(json.dumps({"files": files}), encoding="utf-8")
            info = check_cache(cache, {}, (), ("S09",), ("eccv-caption",), hash_inputs=True)
            self.assertEqual(info["sample_manifest_files_matched"], 1)
            np.save(scores, [[0, 1]])
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                check_cache(cache, {}, (), ("S09",), ("eccv-caption",), hash_inputs=True)
            np.save(scores, [[1, 0]])
            clean_data = p / "metadata-only"
            shutil.copytree(ROOT / "data/metadata", clean_data / "metadata")
            # A valid but deliberately wrong historical ranking must not be read by default.
            np.save(scores.with_name("orders.npy"), np.array([[1, 0]], dtype=np.int32))
            result = run(cache, p / "out", clean_data, pair_ids=(), single_ids=("S09",),
                         domains=("eccv-caption",))
            with (result / "aggregate.csv").open(encoding="utf-8") as stream:
                score = next(csv.DictReader(stream))
            self.assertEqual(float(score["map_at_r"]), 1)
            self.assertFalse((result / "verification.json").exists())
            with self.assertRaisesRegex(ValueError, "outside the input cache"):
                run(cache, cache / "output", clean_data, pair_ids=(), single_ids=("S09",),
                    domains=("eccv-caption",))

            # Use only the prebuilt index and query embeddings, even with a bad score cache present.
            np.save(scores, [[0.0, 1.0]])
            np.save(scores.with_name("query-vectors.npy"), np.array([[1, 0]], dtype=np.float32))
            check = check_cache(cache, {}, (), ("S09",), ("eccv-caption",),
                                scores_from_index=True, hash_inputs=False)
            self.assertEqual(check["score_source"], "indexed_vectors")
            index_run = run(cache, p / "index-out", clean_data, pair_ids=(), single_ids=("S09",),
                            domains=("eccv-caption",), scores_from_index=True)
            with (index_run / "aggregate.csv").open(encoding="utf-8") as stream:
                self.assertEqual(float(next(csv.DictReader(stream))["map_at_r"]), 1)
            with self.assertRaisesRegex(ValueError, "Archive parity failed"):
                verify_run(index_run, ROOT / "data")
            self.assertTrue((index_run / "verification.json").exists())

    def test_raw_eccv_selection_preserves_positive_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            images.mkdir()
            captions = root / "captions.json"
            refs = root / "eccv.json"
            metadata = {
                "images": [{"id": i, "file_name": f"{i}.jpg"} for i in range(1, 6)],
                "annotations": [{"id": i + 99, "caption": f"caption {i}"} for i in range(1, 6)],
            }
            labels = {str(i + 99): [i] for i in range(1, 6)}
            for i in range(1, 6):
                (images / f"{i}.jpg").write_bytes(b"placeholder for selection")
            captions.write_text(json.dumps(metadata), encoding="utf-8")
            refs.write_text(json.dumps(labels), encoding="utf-8")
            first = select_raw_inputs(images, captions, refs, 2, 4, 0)
            self.assertEqual(first, select_raw_inputs(images, captions, refs, 2, 4, 0))
            gallery, queries, truth = first
            self.assertEqual(len(gallery), 4)
            ids = {r["image_id"] for r in gallery}
            self.assertEqual(len(queries), 2)
            for r in truth:
                self.assertLessEqual(set(r["relevant_image_ids"]), ids)
            self.assertTrue(all(q["query"].startswith("caption") for q in queries))
            (images / Path(gallery[0]["path"]).name).unlink()
            with self.assertRaisesRegex(ValueError, "Original gallery image is missing"):
                select_raw_inputs(images, captions, refs, 2, 4, 0)

    def test_end_to_end_from_synthetic_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            prep = cache / PREPARATION / "evaluation"
            prep.mkdir(parents=True)
            eccv, pb = [], []
            for domain in DOMAINS:
                languages = ("en",) if domain == "eccv-caption" else ("cn", "en")
                qids = [domain + "-" + lang for lang in languages]
                for qid in qids:
                    collection = eccv if domain == "eccv-caption" else pb
                    collection.append({"query_id": qid, "relevant_image_ids": ["a", "b"]})
                for model, scores in (("S16", [0.8, 0.6, 0.2]), ("S09", [0.7, 0.9, 0.2])):
                    p = cache / CACHE_DIRECTORY / model / domain
                    p.mkdir(parents=True)
                    (p / "index.json").write_text(
                        json.dumps({"image_ids": ["a", "b", "c"], "image_vector_path": "image-vectors.npy"}),
                        encoding="utf-8",
                    )
                    (p / "queries.jsonl").write_text("".join(
                        json.dumps({"query_id": qid, "score_row": i, "language": lang, "split": "validation"}) + "\n"
                        for i, (qid, lang) in enumerate(zip(qids, languages, strict=True))
                    ), encoding="utf-8")
                    np.save(p / "scores.npy", [scores] * len(qids))
                    np.save(p / "image-vectors.npy", np.eye(3))
            for name, records in (("eccv-answers", eccv), ("photobench-validation", pb)):
                (prep / (name + ".jsonl")).write_text(
                    "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
                )
            data = ROOT / "data"
            pairs = {r["pair_id"]: r for r in read_csv(data / "metadata/pairs.csv")}
            info = check_cache(cache, pairs, ("P01",), (), DOMAINS)
            self.assertEqual(info["domains"]["album1"]["S16"]["scored_queries"]["PB-CN"]["full_reference"], 1)
            image_path = cache / CACHE_DIRECTORY / "S09/album1/image-vectors.npy"
            hidden = image_path.with_suffix(".backup")
            image_path.rename(hidden)
            try:
                with self.assertRaisesRegex(ValueError, "Put image-vectors.npy next to index.json"):
                    check_cache(cache, pairs, ("P01",), (), ("album1",))
            finally:
                hidden.rename(image_path)
            out = run(cache, Path(tmp) / "out", data, pair_ids=("P01",),
                      single_ids=("S09",), write_rankings=True, hash_inputs=True)
            with (out / "aggregate.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 18)
            self.assertTrue(all(float(r["map_at_r"]) == 1 for r in rows))
            self.assertTrue((out / "rankings/album1/P01/rrf.npy").is_file())
            manifest = json.loads((out / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["inputs_sha256"]), 34)
            summary = {
                (r["kind"], r["id"], r["setting"], r["method"]):
                    {m: float(r[m]) for m in METRIC_NAMES}
                for r in rows
            }
            models = {r["id"]: r for r in json.loads((data / "metadata/encoders.json").read_text(encoding="utf-8"))}
            coverage = _coverage(summary, pairs, models,
                                 read_csv(out / "table1_pairs.csv"), read_csv(out / "table1_singles.csv"),
                                 [], data)
            self.assertEqual(coverage["status"], "partial_main_tables")
            self.assertEqual(coverage["pairs"]["fully_recomputed_entities"], 1)
            self.assertEqual(coverage["pairs"]["expected_entities"], 15)
            self.assertEqual(coverage["tables"]["table1_pair_quality_cells"],
                             {"recomputed": 21, "expected": 63})
            self.assertEqual(coverage["tables"]["table2_entries"], {"recomputed": 0, "expected": 45})


if __name__ == "__main__":
    unittest.main()
