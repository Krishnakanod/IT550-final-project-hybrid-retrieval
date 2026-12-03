"""
Step 5: Cross-encoder re-ranking of the fused top-100  (S5).  No fine-tuning.

    python src/step5_rerank.py --limit 20     # quick trial on 20 test queries per dataset
    python src/step5_rerank.py                # all test queries (about 10-15 minutes on CPU)
    python src/step5_rerank.py --fusion weighted --models minilm

Needs:  pip install sentence-transformers

A bi-encoder embeds query and document SEPARATELY. A cross-encoder reads the query and the
document TOGETHER in one transformer pass, so every query word can attend to every document
word. It is more accurate but needs one model pass per (query, document) pair, which is why
it is applied only to the 100 candidates left by the first stage.

Only the test queries are re-ranked: there is nothing to tune (the model is used as it is),
so validation queries are not needed.

Scores are cached in results/ce_scores/, so an interrupted run resumes where it stopped.
"""
import argparse
import json
import time
from pathlib import Path

from metrics import mean_metrics, per_query_metrics
from step1_load_data import DATA_DIR, find_dataset, load_corpus, load_qrels, load_queries

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LEN = 256
CHECKPOINT_EVERY = 25
RUN_DIR, METRIC_DIR, CE_DIR = Path("results/runs"), Path("results/metrics"), Path("results/ce_scores")


def load_cross_encoder():
    import torch
    from sentence_transformers import CrossEncoder
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return CrossEncoder(MODEL_NAME, max_length=MAX_LEN, device=device), device


def run_one(name, key, fusion, limit, batch_size):
    folder = find_dataset(name)
    corpus, queries = load_corpus(folder), load_queries(folder)
    split = json.load(open(DATA_DIR / "splits" / f"{name}.json", encoding="utf-8"))
    qrels = {}
    for s in ("train", "dev", "test"):
        qrels.update(load_qrels(folder, s) or {})
    try:
        fused = json.load(open(RUN_DIR / f"{name}_{fusion}_{key}.json"))
    except FileNotFoundError as e:
        print(f"[{name}] missing {e.filename} - run step 4 first. Skipping.")
        return
    qids = split["test"][:limit] if limit else split["test"]

    # ---- score (query, document) pairs, resuming from the cache
    CE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CE_DIR / f"{name}_{fusion}_{key}.json"
    cache = json.load(open(cache_path)) if cache_path.exists() else {"scores": {}, "seconds": 0.0, "n": 0}
    todo = [q for q in qids if q not in cache["scores"]]
    device = "cached"
    if todo:
        model, device = load_cross_encoder()
        print(f"[{name}] scoring {len(todo)} queries x {len(fused[todo[0]])} candidates on {device} ...")
        for i, q in enumerate(todo, start=1):
            pairs = [(queries[q], (corpus[d]["title"] + " " + corpus[d]["text"]).strip()) for d, _ in fused[q]]
            t0 = time.time()
            scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
            cache["seconds"] += time.time() - t0
            cache["n"] += 1
            cache["scores"][q] = [[d, float(s)] for (d, _), s in zip(fused[q], scores)]
            if i % CHECKPOINT_EVERY == 0 or i == len(todo):
                json.dump(cache, open(cache_path, "w"))
                print(f"   {i}/{len(todo)} queries done ({cache['seconds'] / cache['n']:.1f} s/query)")

    # ---- re-rank: sort the same 100 candidates by cross-encoder score
    reranked = {q: sorted(cache["scores"][q], key=lambda x: (-x[1], x[0])) for q in qids}
    json.dump(reranked, open(RUN_DIR / f"{name}_rerank_{fusion}_{key}.json", "w"))

    systems = {
        "BM25": json.load(open(RUN_DIR / f"{name}_bm25.json")),
        f"Dense ({key})": json.load(open(RUN_DIR / f"{name}_dense_{key}.json")),
        f"Hybrid {fusion}": fused,
        f"Hybrid {fusion} + rerank": reranked,
    }
    print(f"\n===== {name}: cross-encoder re-ranking of hybrid/{fusion}/{key} =====")
    print(f"model {MODEL_NAME} | max_len {MAX_LEN} | device {device} | "
          f"avg re-rank time {cache['seconds'] / max(cache['n'], 1):.2f} s/query (100 pairs)")
    print(f"TEST results ({len(qids)} queries)")
    print(f"{'system':<28}{'NDCG@10':>9}{'Recall@100':>12}{'MRR@10':>9}{'MAP@100':>10}")
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    for label, run in systems.items():
        pq = per_query_metrics(run, {q: qrels[q] for q in qids})
        m = mean_metrics(pq)
        if label.endswith("rerank") and not limit:
            json.dump(pq, open(METRIC_DIR / f"{name}_rerank_{fusion}_{key}_test.json", "w"))
        print(f"{label:<28}{m['ndcg@10']:>9.4f}{m['recall@100']:>12.4f}{m['mrr@10']:>9.4f}{m['map@100']:>10.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus"])
    ap.add_argument("--models", nargs="+", default=["minilm"], help="which dense model's fused list to re-rank")
    ap.add_argument("--fusion", choices=["rrf", "weighted"], default="rrf")
    ap.add_argument("--limit", type=int, default=0, help="only the first N test queries (quick trial)")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    for ds in args.datasets:
        for mk in args.models:
            run_one(ds, mk, args.fusion, args.limit, args.batch_size)
