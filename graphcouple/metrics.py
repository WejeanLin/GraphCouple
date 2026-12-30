"""Binary retrieval metrics used in the GraphCouple experiments."""
from collections.abc import Collection

import numpy as np

K_VALUES = (1, 5, 10, 20, 30, 50)


def ranking_metrics(order, relevant: Collection[int], *, full_reference=False,
                    cutoffs=K_VALUES):
    """Return fractions, or None for an unscorable query.

    Rankings are complete permutations of zero-based gallery indices. For the
    R07-GT scorer, relevant contains positives in the gallery. To reproduce
    the RRF scorer when there are out-of-gallery positives, set full_reference
    and represent each missing positive with a distinct negative integer.
    """
    order = np.asarray(order)
    if (order.ndim != 1 or order.size == 0 or order.dtype.kind not in "iu"
            or order.min() != 0 or order.max() != order.size - 1
            or np.bincount(order.astype(np.intp), minlength=order.size).max() != 1):
        raise ValueError("order must be a complete nonempty permutation")
    truth = set(relevant)
    if not full_reference:
        truth = {i for i in truth if 0 <= i < len(order)}
    return _metrics_for_order(order, truth, cutoffs)


def _metrics_for_order(order, truth, cutoffs=K_VALUES):
    if not truth:
        return None
    # Only positions up to R or the deepest cutoff affect these metrics.
    r = len(truth)
    depth = min(len(order), max(r, max(cutoffs, default=0)))
    hits = np.fromiter((int(i) in truth for i in order[:depth]), dtype=bool, count=depth)
    cumulative = np.cumsum(hits)
    ap_depth = min(r, depth)
    prefix = hits[:ap_depth] * (cumulative[:ap_depth] / np.arange(1, ap_depth + 1))
    out = {
        "map_at_r": float(prefix.sum() / r),
        "r_precision": float(cumulative[ap_depth - 1] / r),
    }
    for k in cutoffs:
        if k < 1:
            raise ValueError("cutoffs must be positive")
        kk = min(k, depth)
        retrieved = int(cumulative[kk - 1])
        dcg = float((hits[:kk] / np.log2(np.arange(2, kk + 2))).sum())
        idcg = float((1.0 / np.log2(np.arange(2, min(r, k) + 2))).sum())
        out[f"recall_at_{k}"] = retrieved / r
        out[f"hit_at_{k}"] = float(retrieved > 0)
        out[f"ndcg_at_{k}"] = dcg / idcg
    return out
