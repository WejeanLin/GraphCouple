"""GraphCouple (R07-GT) and score/rank fusion for aligned gallery inputs."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Settings:
    pool: int = 30
    k: int = 5
    smoothing: float = 0.1
    coupling: float = 1.0
    band_start: int = 5
    band_stop: int = 100
    anchor_depth: int = 100
    anchor_bonus: float = 0.05
    enabled: bool = True
    graph_a: bool = True
    graph_b: bool = True

    def __post_init__(self):
        sizes = (self.pool, self.k, self.band_start, self.band_stop, self.anchor_depth)
        if any(not isinstance(x, int) for x in sizes) or self.pool < 1 or self.k < 0:
            raise ValueError("pool must be positive and k must be nonnegative")
        if not 0 <= self.band_start <= self.band_stop or self.anchor_depth < 0:
            raise ValueError("invalid rank band or anchor depth")
        for value in (self.smoothing, self.coupling, self.anchor_bonus):
            if not np.isfinite(value) or value < 0:
                raise ValueError("smoothing, coupling and anchor_bonus must be finite and nonnegative")


def _scores(scores_a, scores_b):
    a, b = (np.asarray(x, dtype=np.float64) for x in (scores_a, scores_b))
    if a.ndim != 1 or a.size == 0 or a.shape != b.shape:
        raise ValueError("Pass two nonempty score vectors in the same gallery order.")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Scores must be finite.")
    return a, b


def _normalize(scores):
    return (np.clip(scores, -1.0, 1.0) + 1.0) / 2.0


def _order(scores):
    return np.argsort(-scores, kind="stable")


def _positions(scores):
    order = _order(scores)
    positions = np.empty_like(order)
    positions[order] = np.arange(order.size)
    return positions


def _weight(weight):
    if not 0 < weight < 1:
        raise ValueError("A's fusion weight must lie strictly between 0 and 1.")
    return float(weight)


def avg_scores(scores_a, scores_b, weight=0.5):
    """Direct score fusion, with weight assigned to encoder A."""
    a, b = _scores(scores_a, scores_b)
    w = _weight(weight)
    return w * _normalize(a) + (1.0 - w) * _normalize(b)


def rrf_scores(scores_a, scores_b):
    """Score the two complete gallery rankings using one-based RRF with c=60."""
    a, b = _scores(scores_a, scores_b)
    return 1.0 / (61 + _positions(a)) + 1.0 / (61 + _positions(b))


def _images(vectors, size):
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] != size or vectors.shape[1] == 0:
        raise ValueError("Image rows must match the gallery score vectors.")
    if not np.isfinite(vectors).all():
        raise ValueError("Image vectors must be finite.")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4, rtol=0):
        raise ValueError("Pass unit-normalized image vectors for each encoder.")
    return vectors


def _laplacian(vectors, k):
    sim = np.clip(vectors @ vectors.T, -1.0, 1.0)
    np.fill_diagonal(sim, -2.0)
    n = len(sim)
    neighbors = np.argsort(-sim, axis=1, kind="stable")[:, : min(k, n - 1)]
    edges = np.zeros((n, n), dtype=bool)
    edges[np.arange(n)[:, None], neighbors] = True
    reciprocal = edges & edges.T
    return np.diag(reciprocal.sum(axis=1).astype(np.float64)) - reciprocal


def _coordinate(ya, yb, la, lb, w, settings):
    identity = np.eye(len(ya))
    aa, ab = 2.0 * w, 2.0 * (1.0 - w)
    lam, rho = settings.smoothing, settings.coupling
    if rho == 0:
        fa = np.linalg.solve(identity + lam * la, ya) if settings.graph_a else ya
        fb = np.linalg.solve(identity + lam * lb, yb) if settings.graph_b else yb
        return w * fa + (1.0 - w) * fb
    cross = rho * identity
    la = la if settings.graph_a else 0.0
    lb = lb if settings.graph_b else 0.0
    system = np.block([
        [aa * (identity + lam * la) + cross, -cross],
        [-cross, ab * (identity + lam * lb) + cross],
    ])
    fa, fb = np.split(np.linalg.solve(system, np.r_[aa * ya, ab * yb]), 2)
    return w * fa + (1.0 - w) * fb


def _prepare_gallery(images_a, images_b, size):
    xa, xb = (_images(x, size) for x in (images_a, images_b))
    ua = xa / np.linalg.norm(xa, axis=1, keepdims=True)
    ub = xb / np.linalg.norm(xb, axis=1, keepdims=True)
    return xa, xb, ua, ub


def _graphcouple_prepared(a, b, gallery, w, settings):
    a, b = _scores(a, b)
    ya, yb = _normalize(a), _normalize(b)
    base = w * ya + (1.0 - w) * yb
    if not settings.enabled:
        return base
    xa, xb, unit_a, unit_b = gallery

    selected = np.union1d(_order(ya)[:settings.pool], _order(yb)[:settings.pool])
    la, lb = (_laplacian(x[selected], settings.k) for x in (xa, xb))
    refined = _coordinate(ya[selected], yb[selected], la, lb, w, settings)
    key = base.copy()
    key[selected[_order(refined)]] = np.sort(base[selected])[::-1]

    band = _order(base)[settings.band_start:settings.band_stop]
    reranked = base.copy()
    reranked[band[_order(key[band])]] = base[band]

    top = _order(reranked)[0]
    anchors = (top, np.argmax(ya), np.argmax(yb))
    final = reranked.copy()
    positions = _order(reranked)[:settings.anchor_depth]
    if settings.anchor_bonus and positions.size:
        u_a, u_b = unit_a[positions], unit_b[positions]
        sim = sum(
            0.5 * (
                (u_a @ unit_a[i] + 1.0) / 2.0
                + (u_b @ unit_b[i] + 1.0) / 2.0
            )
            for i in anchors
        ) / len(anchors)
        final[positions] += settings.anchor_bonus * sim
    final[top] = np.nextafter(final.max(), np.float64(np.inf))
    return final



def graphcouple_scores(scores_a, scores_b, images_a, images_b, weight=0.5,
                       settings=Settings()):
    """Return one query's full-gallery R07-GT scores."""
    a, b = _scores(scores_a, scores_b)
    w = _weight(weight)
    gallery = _prepare_gallery(images_a, images_b, a.size) if settings.enabled else None
    return _graphcouple_prepared(a, b, gallery, w, settings)


def score_order(scores, *, image_ids=None):
    """Return descending ranks with stable gallery or explicit image-ID ties."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("scores must be a nonempty finite vector")
    if image_ids is None:
        return _order(scores)
    ids = np.asarray(image_ids, dtype=str)
    if ids.shape != scores.shape or len(np.unique(ids)) != len(ids):
        raise ValueError("image IDs must be unique and aligned with scores")
    return np.lexsort((ids, -scores))


def rank(scores_a, scores_b, images_a, images_b, *, weight=0.5,
         settings=Settings(), image_ids=None):
    """Rank the full gallery. Supply image_ids for the paper's final ties."""
    scores = graphcouple_scores(scores_a, scores_b, images_a, images_b, weight, settings)
    return score_order(scores, image_ids=image_ids)
