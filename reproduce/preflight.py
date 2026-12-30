"""Read-only checks for a selected paper-cache replay."""
import json

from .cache import CACHE_DIRECTORY, LABEL_FILES, align, evaluation_queries, read_encoder, read_labels, sha256


def check_cache(cache, pairs, pair_ids, single_ids, domains, *, hash_inputs=False,
                scores_from_index=False):
    labels = [cache / filename for filename in LABEL_FILES
              if any(domain in domains for domain in LABEL_FILES[filename])]
    for path in labels:
        if not path.is_file():
            raise ValueError(f"Missing relevance file: {path}")
    refs = read_labels(cache, domains)
    pair_models = {pairs[p][k] for p in pair_ids for k in ("model_a_id", "model_b_id")}
    models = sorted(pair_models | set(single_ids))
    if not models:
        raise ValueError("Select at least one pair or single encoder.")
    found = set(labels)
    report = {}
    for domain in domains:
        blocks = {}
        counts = {}
        for model in models:
            try:
                block = read_encoder(cache, domain, model, vectors=model in pair_models,
                                     scores_from_index=scores_from_index)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                folder = cache / CACHE_DIRECTORY / model / domain
                raise ValueError(f"{model}/{domain} at {folder}: {exc}") from exc
            blocks[model] = block
            found.update(block.inputs)
            scoped = {}
            for _, _, setting, within, full in evaluation_queries(block, refs, domain):
                if full:
                    row = scoped.setdefault(setting, {"full_reference": 0, "gallery_reference": 0})
                    row["full_reference"] += 1
                    row["gallery_reference"] += bool(within)
            needed = ("Ext-COCO",) if domain == "eccv-caption" else ("PB-CN", "PB-EN")
            missing = [s for s in needed if s not in scoped or not scoped[s]["gallery_reference"]]
            if missing:
                raise ValueError(f"{model}/{domain}: no scored in-gallery queries for {', '.join(missing)}")
            counts[model] = {
                "gallery_images": len(block.image_ids),
                "score_rows": len(block.queries),
                "scored_queries": scoped,
                "vector_source": str(block.vector_path) if block.vector_path else None,
            }
        for pair in pair_ids:
            spec = pairs[pair]
            try:
                align(blocks[spec["model_a_id"]], blocks[spec["model_b_id"]])
            except ValueError as exc:
                raise ValueError(f"{pair}/{domain}: {exc}") from exc
        report[domain] = counts

    result = {"status": "ready_for_selected_replay", "domains": report,
              "pairs": list(pair_ids), "singles": list(single_ids), "files_checked": len(found),
              "score_source": "indexed_vectors" if scores_from_index else "saved_scores"}
    if hash_inputs:
        manifest = cache / "sample-manifest.json"
        expected = json.loads(manifest.read_text(encoding="utf-8")).get("files", {}) if manifest.is_file() else {}
        hashes = {}
        matched = 0
        for path in sorted(found):
            digest = sha256(path)
            hashes[str(path)] = digest
            if path.is_relative_to(cache):
                row = expected.get(path.relative_to(cache).as_posix())
                if row is not None:
                    if digest != row["sha256"] or path.stat().st_size != row["bytes"]:
                        raise ValueError(f"Sample manifest checksum mismatch: {path}")
                    matched += 1
        result["inputs_sha256"] = hashes
        result["sample_manifest_files_matched"] = matched
    return result
