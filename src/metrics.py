"""Retrieval metrics for ranked event_id lists against a relevance set."""


def recall_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = set(ranked_ids[:k])
    return len(top_k & relevant) / len(relevant)


def precision_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = set(ranked_ids[:k])
    return len(top_k & relevant) / k


def average_precision(ranked_ids: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    precisions = []
    for i, eid in enumerate(ranked_ids, start=1):
        if eid in relevant:
            hits += 1
            precisions.append(hits / i)
    if not precisions:
        return 0.0
    return sum(precisions) / len(relevant)


def ndcg_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    import math

    if not relevant:
        return 0.0
    dcg = 0.0
    for i, eid in enumerate(ranked_ids[:k], start=1):
        if eid in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def mrr(ranked_ids: list[str], relevant: set[str]) -> float:
    for i, eid in enumerate(ranked_ids, start=1):
        if eid in relevant:
            return 1.0 / i
    return 0.0


def auc_roc(ranked_ids: list[str], relevant: set[str]) -> float | None:
    """Per-query ROC AUC computed from the ranking (Mann-Whitney U).

    Returns None when every candidate is relevant or none is; callers skip it.
    """
    neg_total = sum(1 for eid in ranked_ids if eid not in relevant)
    pos_total = len(ranked_ids) - neg_total
    if pos_total == 0 or neg_total == 0:
        return None
    concordant = 0
    neg_below = 0  # negatives seen so far, walking from the worst-ranked end
    for eid in reversed(ranked_ids):
        if eid in relevant:
            concordant += neg_below
        else:
            neg_below += 1
    return concordant / (pos_total * neg_total)


def roc_curve_points(ranked_ids: list[str], relevant: set[str]):
    """(fpr, tpr) points of this query's ROC curve, one per rank cutoff.

    None when undefined, as in auc_roc.
    """
    neg_total = sum(1 for eid in ranked_ids if eid not in relevant)
    pos_total = len(ranked_ids) - neg_total
    if pos_total == 0 or neg_total == 0:
        return None
    tp = fp = 0
    fpr, tpr = [0.0], [0.0]
    for eid in ranked_ids:
        if eid in relevant:
            tp += 1
        else:
            fp += 1
        fpr.append(fp / neg_total)
        tpr.append(tp / pos_total)
    return fpr, tpr


def precision_recall_points(ranked_ids: list[str], relevant: set[str]):
    """(recall, precision) points of this query's PR curve, one per relevant hit.

    None when `relevant` is empty.
    """
    if not relevant:
        return None
    n_relevant = len(relevant)
    hits = 0
    recall, precision = [0.0], [1.0]
    for i, eid in enumerate(ranked_ids, start=1):
        if eid in relevant:
            hits += 1
            recall.append(hits / n_relevant)
            precision.append(hits / i)
    return recall, precision


def evaluate_queries(queries: list[dict], rank_fn, ks=(1, 5, 10)) -> dict:
    """Mean metrics over queries; rank_fn(query) returns the match's event_ids, best first."""
    totals = {f"recall@{k}": 0.0 for k in ks}
    totals["map"] = 0.0
    totals["mrr"] = 0.0
    totals["auc"] = 0.0
    totals.update({f"ndcg@{k}": 0.0 for k in ks})
    n = 0
    n_auc = 0  # AUC has its own denominator: it is undefined when a match has no negatives
    for q in queries:
        relevant = set(q["relevant"])
        if not relevant:
            continue
        ranked = rank_fn(q)
        if len(set(ranked)) != len(ranked):  # a repeated relevant id would push AP/nDCG above 1
            raise ValueError(f"ranking for {q.get('query_id')} repeats an event_id")
        for k in ks:
            totals[f"recall@{k}"] += recall_at_k(ranked, relevant, k)
            totals[f"ndcg@{k}"] += ndcg_at_k(ranked, relevant, k)
        totals["map"] += average_precision(ranked, relevant)
        totals["mrr"] += mrr(ranked, relevant)
        auc = auc_roc(ranked, relevant)
        if auc is not None:
            totals["auc"] += auc
            n_auc += 1
        n += 1
    if n == 0:
        return {k: 0.0 for k in totals}
    out = {k: v / n for k, v in totals.items() if k != "auc"}
    out["auc"] = totals["auc"] / n_auc if n_auc else 0.0
    return out
