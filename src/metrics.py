"""
Evaluation metrics shared by every step.

A "run" is a dict   {query_id: [(doc_id, score), ...]}   sorted best-first.
"qrels" is a dict   {query_id: {doc_id: relevance}}      (relevance > 0 means relevant).

Metrics (same definitions as BEIR / pytrec_eval, so results are comparable):
    NDCG@10     graded gain = relevance label, log2 discount
    Recall@100  relevant docs found in top 100 / all relevant docs
    MRR@10      1 / rank of the first relevant doc in the top 10 (0 if none)
    MAP@100     average precision over the top 100
"""
import math


def per_query_metrics(run, qrels, k_ndcg=10, k_rec=100, k_mrr=10, k_map=100):
    out = {}
    for qid, rel in qrels.items():
        pos = {d: r for d, r in rel.items() if r > 0}
        if not pos:                      # no relevant docs -> query cannot be scored
            continue
        ranked = [d for d, _ in run.get(qid, [])]

        dcg = sum(pos.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k_ndcg]))
        ideal = sorted(pos.values(), reverse=True)[:k_ndcg]
        idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))

        recall = sum(1 for d in ranked[:k_rec] if d in pos) / len(pos)

        mrr = 0.0
        for i, d in enumerate(ranked[:k_mrr]):
            if d in pos:
                mrr = 1.0 / (i + 1)
                break

        hits, ap = 0, 0.0
        for i, d in enumerate(ranked[:k_map]):
            if d in pos:
                hits += 1
                ap += hits / (i + 1)

        out[qid] = {"ndcg@10": dcg / idcg, "recall@100": recall,
                    "mrr@10": mrr, "map@100": ap / len(pos)}
    return out


def mean_metrics(per_query):
    keys = ["ndcg@10", "recall@100", "mrr@10", "map@100"]
    n = max(len(per_query), 1)
    return {k: sum(m[k] for m in per_query.values()) / n for k in keys}
