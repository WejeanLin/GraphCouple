"""A tiny example with different embedding dimensions on the two sides."""
import numpy as np

from graphcouple import Settings, avg_scores, rank, ranking_metrics, rrf_scores, score_order

scores_a = np.array([0.82, 0.76, 0.34, 0.10])
scores_b = np.array([0.61, 0.85, 0.35, 0.14])
images_a = np.array([[1, 0], [0.8, 0.6], [0, 1], [-1, 0]])
images_b = np.array([[1, 0, 0], [0.6, 0.8, 0], [0, 1, 0], [0, 0, 1]])
ids = ("a", "b", "c", "d")
order = rank(scores_a, scores_b, images_a, images_b, image_ids=ids)
disabled = rank(scores_a, scores_b, images_a, images_b, image_ids=ids,
                settings=Settings(enabled=False))
expected = [1, 0, 2, 3]
assert order.tolist() == expected, order
assert disabled.tolist() == score_order(avg_scores(scores_a, scores_b), image_ids=ids).tolist()
print("GraphCouple", order.tolist())
print("RRF", score_order(rrf_scores(scores_a, scores_b)).tolist())
print("A75", score_order(avg_scores(scores_a, scores_b, 0.75)).tolist())
print("GraphCouple mAP@R:", ranking_metrics(order, {1})["map_at_r"])
