# R07-GT algorithm specification

## Inputs and outputs

`graphcouple.rank(a, b, images_a, images_b, weight=0.5, image_ids=None)` returns a complete permutation of zero-based gallery indices. Use `graphcouple_scores` for full-gallery scores. The ordinal tie break at the final sort is ascending string image ID when supplied, and original gallery order otherwise. The published R07-GT evaluator supplies IDs. The historical RRF route sorts both inputs and the resulting fusion scores stably by gallery position.

Scores are finite cosine similarities, one per image and per encoder. GraphCouple clips them to [-1,1] and maps them to [0,1]. Pass finite unit-normalized image rows, with one row per score in exactly the same order. The two dimensions may differ. The API validates the shapes, norms and finite values.

## Default settings and equations

| Setting | Default | Operation |
| --- | ---: | --- |
| pool | 30 | Take the top candidates per encoder and form their union |
| k | 5 | Build each binary mutual-neighbor graph on that union |
| smoothing | 0.1 | Scale each graph Laplacian |
| coupling | 1.0 | Couple the two scores of the same candidate |
| band_start, band_stop | 5, 100 | Reorder only within this zero-based half-open band |
| anchor_depth | 100 | Score relevance to the three anchors for the current leading positions |
| anchor_bonus | 0.05 | Multiply the average of the two-space, three-anchor cosine scores |
| enabled, graph_a, graph_b | true | Run GraphCouple with both graphs |

In `core.py`, `_normalize` and the weighted base implement Eqs. (1)–(2). `_laplacian` implements Eqs. (3)–(4). `_coordinate` implements the stationary system from Eqs. (5)–(6). `_graphcouple_prepared` applies the paper's band reordering, anchor bonus and first-result restoration. Original scores and candidate sorting break ties stably by gallery position.

Short galleries use the available candidate count and clip the graph neighbors to the number of other candidates. The rank band and anchor depth are clipped by slicing. One image is supported. A zero-length gallery, nonfinite values and nonunit vectors are errors. `Settings(enabled=False)` returns direct fusion. Disabling a graph or coupling is a partial ablation with the remaining operations still enabled.

With n ≤ 60 candidates, graph construction uses O(n²(d_A+d_B)) arithmetic, and the dense system uses O((2n)³). The implementation holds the full image embeddings and one query's score vectors. It evaluates the anchors only on the active leading positions, after the full-gallery sorting steps.

## Retrieval metrics

`ranking_metrics(order, relevant)` produces mAP@R, R-precision, and Recall, Hit, and nDCG at 1, 5, 10, 20, 30, and 50. It returns fractions and returns `None` for a query with no scored positives. R07-GT uses positives present in the gallery. The historical baseline scorer uses the full reference set. The replay entry point supplies the appropriate reference set for each method.
