import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def compute_score(pos_scores, neg_scores, scores=None):
    results = {}
    pos_scores_np = np.array(pos_scores)
    neg_scores_np = np.array(neg_scores)
    t_scores = np.concatenate([pos_scores_np, neg_scores_np])
    t_labels = np.concatenate([np.ones(len(pos_scores_np)), np.zeros(len(neg_scores_np))])

    if scores is None:
        results["auc"] = roc_auc_score(t_labels, t_scores)
        results["ap"] = average_precision_score(t_labels, t_scores)
        return results

    if "auc" in scores:
        results["auc"] = roc_auc_score(t_labels, t_scores)
    if "ap" in scores:
        results["ap"] = average_precision_score(t_labels, t_scores)
    return results


def evaluate_mrr(pos_scores, neg_scores):
    reciprocal_ranks = []
    neg_scores = list(neg_scores)

    for pos_score in pos_scores:
        all_scores = np.array([pos_score] + neg_scores)
        rank = np.sum(all_scores >= pos_score)
        reciprocal_ranks.append(1.0 / rank)

    return float(np.mean(reciprocal_ranks))


def compute_hits_at_k(pos_scores, neg_scores, k):
    hits = 0
    neg_scores = list(neg_scores)

    for pos_score in pos_scores:
        combined_scores = np.array(neg_scores + [pos_score])
        ranked_indices = np.argsort(-combined_scores)
        if np.where(ranked_indices == len(neg_scores))[0][0] < k:
            hits += 1

    return hits / len(pos_scores)

