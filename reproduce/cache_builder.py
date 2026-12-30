"""Generate a compatible score cache with a user-supplied encoder adapter."""
import argparse
import importlib
import json
import shutil
from pathlib import Path

import numpy as np

from .cache import CACHE_DIRECTORY, DOMAINS, PREPARATION, read_jsonl, sha256


def _vectors(rows, fn, batch_size):
    blocks = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        block = np.asarray(fn(batch), dtype=np.float32)
        if block.ndim != 2 or len(block) != len(batch) or not np.isfinite(block).all():
            raise ValueError("Encoder adapter must return one finite vector per supplied row")
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        if (norms <= 0).any():
            raise ValueError("Encoder adapter returned a zero vector")
        blocks.append(block / norms)
    return np.concatenate(blocks, axis=0)


def build(prepare_root, output, roster, adapter, model_ids, domains, weights_root, batch_size):
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    preparations = {}
    for domain in domains:
        runtime = prepare_root / "runtime"
        gallery_path = runtime / f"gallery-{domain}.jsonl"
        query_path = runtime / f"queries-{domain}.jsonl"
        gallery, queries = read_jsonl(gallery_path), read_jsonl(query_path)
        gids = [str(row["image_id"]) for row in gallery]
        qids = [str(row["query_id"]) for row in queries]
        if not gids or not qids or len(set(gids)) != len(gids) or len(set(qids)) != len(qids):
            raise ValueError(f"Missing or duplicate image/query IDs in {domain}")
        preparations[domain] = (gallery, queries, gids)
    output.mkdir(parents=True, exist_ok=False)
    # Metadata and labels retain the caller's input protocol and stay in its chosen cache.
    shutil.copytree(prepare_root / "evaluation", output / PREPARATION / "evaluation")
    shutil.copytree(prepare_root / "runtime", output / PREPARATION / "runtime")
    result = {"inputs": {}, "models": {}, "score_dtype": "float32"}
    for p in sorted((output / PREPARATION).rglob("*.jsonl")):
        result["inputs"][p.relative_to(output).as_posix()] = sha256(p)
    for model_id in model_ids:
        spec = roster[model_id]
        encoder = adapter(spec, weights_root)
        model_manifest = {}
        for domain, (gallery, queries, gids) in preparations.items():
            images = _vectors(gallery, encoder.encode_images, batch_size)
            texts = _vectors(queries, encoder.encode_queries, batch_size)
            if texts.shape[1] != images.shape[1]:
                raise ValueError(f"Incompatible dimensions for {model_id}/{domain}")
            dest = output / CACHE_DIRECTORY / model_id / domain
            dest.mkdir(parents=True)
            image_path = dest / "image-vectors.npy"
            np.save(image_path, images)
            np.save(dest / "query-vectors.npy", texts)
            score_path = dest / "scores.npy"
            scores = np.lib.format.open_memmap(score_path, mode="w+", dtype=np.float32,
                                               shape=(len(texts), len(images)))
            # The historical worker uses one float32 matrix-vector product per query.
            for i, query in enumerate(texts):
                scores[i] = images @ query
            scores.flush()
            del scores
            (dest / "index.json").write_text(
                json.dumps({"image_ids": gids, "image_vector_path": image_path.name}) + "\n",
                encoding="utf-8",
            )
            with (dest / "queries.jsonl").open("w", encoding="utf-8") as stream:
                for i, row in enumerate(queries):
                    metadata = {k: row[k] for k in ("query_id", "language", "split", "album") if k in row}
                    stream.write(json.dumps({**metadata, "score_row": i, "status": "ok"}) + "\n")
            model_manifest[domain] = {p.name: sha256(p) for p in sorted(dest.iterdir())}
            print(f"Built {model_id}/{domain}", flush=True)
        result["models"][model_id] = {"revision": spec["revision"], "domains": model_manifest}
        del encoder
    (output / "cache-manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-data", required=True, type=Path,
                        help="Directory containing runtime/ and evaluation/")
    parser.add_argument("--output", required=True, type=Path)
    roster_path = Path(__file__).resolve().parents[1] / "data/metadata/encoders.json"
    parser.add_argument("--roster", type=Path, default=roster_path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--adapter", required=True, help="Import path module:function")
    parser.add_argument("--model", action="append", help="Repeat to select IDs; default all 29")
    parser.add_argument("--domain", choices=DOMAINS, action="append")
    parser.add_argument("--batch-size", type=int, default=32)
    a = parser.parse_args(argv)
    module, sep, factory = a.adapter.partition(":")
    if not sep:
        parser.error("--adapter must be module:function")
    roster = {x["id"]: x for x in json.loads(a.roster.read_text(encoding="utf-8"))}
    adapter = getattr(importlib.import_module(module), factory)
    build(a.prepared_data, a.output, roster, adapter, a.model or tuple(roster),
          a.domain or DOMAINS, a.weights, a.batch_size)


if __name__ == "__main__":
    main()
