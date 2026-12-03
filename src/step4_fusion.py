"""
Step 4: Fusion of BM25 and dense rankings  (S3 = RRF, S4 = weighted).

    python src/step4_fusion.py                          # minilm on both datasets
    python src/step4_fusion.py --models minilm bge e5   # every dense model you have run

It only reads the ranking files saved by steps 2 and 3, so it runs in seconds.

RRF (Reciprocal Rank Fusion), c = 60:
    score(d) = sum over the two lists of 1 / (c + rank(d))        rank starts at 1
    A document missing from a list adds 0 for that list. Only RANKS are used,
    so BM25 and cosine scores never have to be put on the same scale.

Weighted fusion:
    1. For each query, min-max normalise each list's scores to [0, 1].
    2. score(d) = alpha * bm25_norm(d) + (1 - alpha) * dense_norm(d)   (missing -> 0)
    3. alpha is chosen on the VALIDATION queries only (grid 0.1, ..., 0.9).
       alpha = 1 is pure BM25, alpha = 0 is pure dense.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from metrics import mean_metrics, per_query_metrics
from step1_load_data import DATA_DIR, find_dataset, load_qrels

RUN_DIR, METRIC_DIR, TUNE_DIR = Path("results/runs"), Path("results/metrics"), Path("results/tuning")
TOPK = 100
RRF_C = 60
ALPHA_GRID = [round(a * 0.1, 1) for a in range(1, 10)]  # actual hybrids only
C_SWEEP = [10, 30, 60, 100]           # optional sensitivity; main RRF uses c=60


def _top(scores, topk):
    # ties are broken by document id so results never change from run to run
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:topk]


def rrf(lists, c=RRF_C, topk=TOPK):
    fused = defaultdict(float)
    for lst in lists:
        for rank, (doc, _) in enumerate(lst, start=1):
            fused[doc] += 1.0 / (c + rank)
    return _top(fused, topk)


def minmax(lst):
    if not lst:
        return {}
    scores = [s for _, s in lst]
    lo, hi = min(scores), max(scores)
    return {d: ((s - lo) / (hi - lo) if hi > lo else 1.0) for d, s in lst}


def weighted(bm25_list, dense_list, alpha, topk=TOPK):
    if alpha == 1:
        return bm25_list[:topk]
    if alpha == 0:
        return dense_list[:topk]
    a, b = minmax(bm25_list), minmax(dense_list)
    fused = {d: alpha * a.get(d, 0.0) + (1 - alpha) * b.get(d, 0.0) for d in set(a) | set(b)}
    return _top(fused, topk)


def fuse_all(bm25, dense, qids, fn):
    return {q: fn(bm25[q], dense[q]) for q in qids}


def ndcg(run, qrels, qids):
    return mean_metrics(per_query_metrics(run, {q: qrels[q] for q in qids}))["ndcg@10"]


def run_one(name, key):
    folder = find_dataset(name)
    split = json.load(open(DATA_DIR / "splits" / f"{name}.json", encoding="utf-8"))
    qrels = {}
    for s in ("train", "dev", "test"):
        qrels.update(load_qrels(folder, s) or {})
    try:
        bm25 = json.load(open(RUN_DIR / f"{name}_bm25.json"))
        dense = json.load(open(RUN_DIR / f"{name}_dense_{key}.json"))
    except FileNotFoundError as e:
        print(f"[{name}/{key}] missing {e.filename} - run step 2 / step 3 first. Skipping.")
        return
    val, test = split["val"], split["test"]

    # --- tune alpha on validation queries only
    curve = {a: ndcg(fuse_all(bm25, dense, val, lambda x, y, a=a: weighted(x, y, a)), qrels, val)
             for a in ALPHA_GRID}
    best_alpha = max(ALPHA_GRID, key=lambda a: curve[a])
    c_curve = {c: ndcg(fuse_all(bm25, dense, val, lambda x, y, c=c: rrf([x, y], c)), qrels, val)
               for c in C_SWEEP}

    systems = {
        "BM25": bm25,
        f"Dense ({key})": dense,
        f"Hybrid RRF (c={RRF_C})": fuse_all(bm25, dense, val + test, lambda x, y: rrf([x, y])),
        f"Hybrid weighted (a={best_alpha})": fuse_all(
            bm25, dense, val + test, lambda x, y: weighted(x, y, best_alpha)),
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(systems[f"Hybrid RRF (c={RRF_C})"], open(RUN_DIR / f"{name}_rrf_{key}.json", "w"))
    json.dump(systems[f"Hybrid weighted (a={best_alpha})"], open(RUN_DIR / f"{name}_weighted_{key}.json", "w"))
    json.dump({"alpha_curve_val_ndcg10": curve, "best_alpha": best_alpha, "rrf_c_curve_val_ndcg10": c_curve},
              open(TUNE_DIR / f"{name}_{key}_fusion.json", "w"))

    print(f"\n===== {name}: fusion of BM25 + dense/{key} =====")
    print("validation NDCG@10 by alpha (weight on BM25):")
    print("  " + "  ".join(f"{a:.1f}:{curve[a]:.3f}" for a in ALPHA_GRID) + f"   -> best alpha = {best_alpha}")
    print("validation NDCG@10 by RRF constant c:  " + "  ".join(f"{c}:{v:.3f}" for c, v in c_curve.items()))
    print(f"\nTEST results ({len(test)} queries)")
    print(f"{'system':<26}{'NDCG@10':>9}{'Recall@100':>12}{'MRR@10':>9}{'MAP@100':>10}")
    tags = {"BM25": "bm25", f"Dense ({key})": f"dense_{key}",
            f"Hybrid RRF (c={RRF_C})": f"rrf_{key}", f"Hybrid weighted (a={best_alpha})": f"weighted_{key}"}
    for label, run in systems.items():
        pq = per_query_metrics(run, {q: qrels[q] for q in test})
        json.dump(pq, open(METRIC_DIR / f"{name}_{tags[label]}_test.json", "w"))
        json.dump(per_query_metrics(run, {q: qrels[q] for q in val}),
                  open(METRIC_DIR / f"{name}_{tags[label]}_val.json", "w"))
        m = mean_metrics(pq)
        print(f"{label:<26}{m['ndcg@10']:>9.4f}{m['recall@100']:>12.4f}{m['mrr@10']:>9.4f}{m['map@100']:>10.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus"])
    ap.add_argument("--models", nargs="+", default=["minilm"])
    args = ap.parse_args()
    for ds in args.datasets:
        for mk in args.models:
            run_one(ds, mk)
