"""Read the frozen experiment cache or a compatible locally generated cache."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DOMAINS = ("eccv-caption", "album1", "album2", "album3")
CACHE_DIRECTORY = "attempt-direct-gpu3-001"
PREPARATION = "preparation-3764"
LABEL_FILES = {
    f"{PREPARATION}/evaluation/eccv-answers.jsonl": ("eccv-caption",),
    f"{PREPARATION}/evaluation/photobench-validation.jsonl": DOMAINS[1:],
}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def _relative_vector_path(path, source, filename):
    local = path / filename
    if local.is_file():
        return local
    path_value = Path(source)
    recorded = path_value if path_value.is_absolute() else path / path_value
    if recorded.is_file():
        return recorded
    raise FileNotFoundError(
        f"Missing image vector file. Put {filename} next to index.json at {path}, "
        f"or update image_vector_path to a readable file (recorded: {source})."
    )


def read_labels(root, domains=DOMAINS):
    refs = {}
    selected = set(domains)
    for filename, supported in LABEL_FILES.items():
        if not selected.intersection(supported):
            continue
        path = root / filename
        if not path.is_file():
            continue
        for record in read_jsonl(path):
            q = str(record["query_id"])
            if q in refs:
                raise ValueError(f"Duplicate relevance record for {q}")
            refs[q] = {str(i) for i in record["relevant_image_ids"]}
    if not refs:
        raise ValueError(f"No relevance records under {root / PREPARATION}")
    return refs


class IndexedScores:
    """A row-addressable score view over existing gallery and query vectors."""

    def __init__(self, images, queries, expected):
        if (queries.ndim != 2 or images.ndim != 2
                or queries.shape[1] != images.shape[1]
                or (len(queries), len(images)) != expected):
            raise ValueError("Query vectors and existing image index are misaligned")
        if images.dtype != np.float32 or queries.dtype != np.float32:
            raise ValueError("The historical indexed scorer expects float32 vectors")
        self.images = images
        self.queries = queries
        self.shape = expected

    def __getitem__(self, row):
        return self.images @ self.queries[row]


@dataclass
class EncoderCache:
    image_ids: tuple[str, ...]
    queries: tuple
    scores: np.ndarray | IndexedScores
    images: np.ndarray | None
    inputs: tuple[Path, ...]
    vector_path: Path | None


def read_encoder(root, domain, model, *, vectors=True, scores_from_index=False):
    p = root / CACHE_DIRECTORY / model / domain
    index = p / "index.json"
    metadata = json.loads(index.read_text(encoding="utf-8"))
    image_ids = tuple(str(i) for i in metadata["image_ids"])
    if not image_ids or len(set(image_ids)) != len(image_ids):
        raise ValueError(f"Gallery IDs must be unique in {index}")
    query_path = p / "queries.jsonl"
    queries = tuple(sorted(read_jsonl(query_path), key=lambda r: r["score_row"]))
    qids = [str(q["query_id"]) for q in queries]
    if (not queries or len(set(qids)) != len(qids)
            or any(q["score_row"] != j for j, q in enumerate(queries))):
        raise ValueError(f"Invalid query rows in {query_path}")
    expected = (len(queries), len(image_ids))
    files = [index, query_path]
    images = None
    vector_path = None
    if vectors or scores_from_index:
        vector_path = _relative_vector_path(p, metadata["image_vector_path"], "image-vectors.npy")
        images = np.load(vector_path, mmap_mode="r", allow_pickle=False)
        if images.ndim != 2 or len(images) != len(image_ids):
            raise ValueError(f"Image vectors must align with gallery in {p}")
        files.append(vector_path)
    if scores_from_index:
        query_vectors = p / "query-vectors.npy"
        queries_array = np.load(query_vectors, mmap_mode="r", allow_pickle=False)
        scores = IndexedScores(images, queries_array, expected)
        files.append(query_vectors)
    else:
        scores_path = p / "scores.npy"
        scores = np.load(scores_path, mmap_mode="r", allow_pickle=False)
        if scores.shape != expected:
            raise ValueError(f"Invalid scores shape in {p}: {scores.shape} != {expected}")
        files.append(scores_path)
    return EncoderCache(image_ids, queries, scores, images, tuple(files), vector_path)


def align(left, right):
    if left.image_ids != right.image_ids:
        raise ValueError("A/B gallery IDs or order differ")
    for a, b in zip(left.queries, right.queries, strict=True):
        keys = ("query_id", "split", "language")
        if any(a.get(k) != b.get(k) for k in keys):
            raise ValueError("A/B query IDs, order, language or split differ")


def evaluation_queries(cache, refs, domain):
    """Yield scored query row, ID, scope, and both historical relevance sets."""
    positions = {image_id: i for i, image_id in enumerate(cache.image_ids)}
    for i, q in enumerate(cache.queries):
        if domain != "eccv-caption" and q.get("split") != "validation":
            continue
        query_id = str(q["query_id"])
        truth = refs.get(query_id)
        if not truth:
            continue
        if q.get("status", "ok") != "ok":
            raise ValueError(f"Failed scoring query {domain} row {i}")
        lang = q.get("language") or query_id.rsplit("-", 1)[-1]
        scope = "Ext-COCO" if domain == "eccv-caption" else {"cn": "PB-CN", "en": "PB-EN"}[lang]
        within = {positions[k] for k in truth if k in positions}
        missing = len(truth) - len(within)
        full = within | set(range(-missing, 0))
        yield i, query_id, scope, within, full
