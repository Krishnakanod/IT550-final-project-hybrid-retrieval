"""
Step 3: Dense retrieval with pretrained bi-encoders (System S2).  No fine-tuning.

    python src/step3_dense.py                                   # MiniLM on both datasets
    python src/step3_dense.py --models minilm bge e5            # all three models
    python src/step3_dense.py --models bge --datasets scifact

Needs:  pip install sentence-transformers          (FAISS is reserved for the final pipeline)

How it works
  1. A bi-encoder turns every document into a vector (done once, then cached on disk).
  2. The query is turned into a vector with the SAME model.
  3. Vectors are L2-normalised, so cosine similarity == inner product.
  4. The 100 documents with the highest similarity are the ranking.

Models differ in how they want text to be written, so each gets its own prefix:
  MiniLM : no prefix.
  bge    : queries start with an instruction sentence, documents have no prefix.
  e5     : "query: " for queries and "passage: " for documents.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from metrics import mean_metrics, per_query_metrics
from step1_load_data import DATA_DIR, find_dataset, load_corpus, load_qrels, load_queries

MODELS = {
    "minilm_ft": dict(name="dataset-specific checkpoint", q_prefix="", d_prefix=""),
    "minilm": dict(name="sentence-transformers/all-MiniLM-L6-v2", q_prefix="", d_prefix=""),
    "bge": dict(name="BAAI/bge-small-en-v1.5",
                q_prefix="Represent this sentence for searching relevant passages: ", d_prefix=""),
    "e5": dict(name="intfloat/e5-small-v2", q_prefix="query: ", d_prefix="passage: "),
}
MAX_SEQ_LEN = 256     # same for every model, so the comparison is fair and CPU time stays low
TOPK = 100
RUN_DIR, METRIC_DIR, EMB_DIR = Path("results/runs"), Path("results/metrics"), Path("results/embeddings")


def load_model(key, max_len, dataset=None):
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = str(Path("results/checkpoints") / f"{dataset}_dense") if key == "minilm_ft" else MODELS[key]["name"]
    if key == "minilm_ft" and not Path(model_name).exists():
        raise FileNotFoundError(f"Train the dense model first: {model_name}")
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_len
    return model, device


def encode(model, texts, prefix, batch_size):
    emb = model.encode([prefix + t for t in texts], batch_size=batch_size,
                       normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    return emb.astype(np.float32)


def top_k(q_emb, d_emb, k):
    """NumPy exact cosine search; FAISS is reserved for the final pipeline."""
    k = min(k, d_emb.shape[0])
    sims = q_emb @ d_emb.T
    idx = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(sims, idx, 1), idx, "NumPy exact cosine search"


def get_embeddings(name, key, corpus, queries, qids, batch_size):
    """Encode once, cache in results/embeddings so reruns and later steps are instant."""
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    path = EMB_DIR / f"{name}_{key}.npz"
    doc_ids = list(corpus)
    if path.exists():
        z = np.load(path)
        if list(z["doc_ids"]) == doc_ids and list(z["q_ids"]) == qids and int(z["max_len"]) == MAX_SEQ_LEN:
            print(f"loaded cached embeddings: {path}")
            return z["doc_emb"], z["q_emb"], float(z["encode_seconds"]), str(z["device"]), int(z["max_len"])
    cfg = MODELS[key]
    model, device = load_model(key, MAX_SEQ_LEN, name)
    docs = [(d["title"] + " " + d["text"]).strip() for d in corpus.values()]
    t0 = time.time()
    doc_emb = encode(model, docs, cfg["d_prefix"], batch_size)
    encode_seconds = time.time() - t0
    q_emb = encode(model, [queries[q] for q in qids], cfg["q_prefix"], batch_size)
    np.savez_compressed(path, doc_emb=doc_emb, q_emb=q_emb, doc_ids=np.array(doc_ids),
                        q_ids=np.array(qids), encode_seconds=encode_seconds,
                        device=device, max_len=MAX_SEQ_LEN)
    return doc_emb, q_emb, encode_seconds, device, MAX_SEQ_LEN


def run_one(name, key, batch_size):
    folder = find_dataset(name)
    corpus, queries = load_corpus(folder), load_queries(folder)
    split = json.load(open(DATA_DIR / "splits" / f"{name}.json", encoding="utf-8"))
    qrels = {}
    for s in ("train", "dev", "test"):
        qrels.update(load_qrels(folder, s) or {})

    qids = split["val"] + split["test"]
    doc_emb, q_emb, enc_s, device, max_len = get_embeddings(name, key, corpus, queries, qids, batch_size)

    t0 = time.time()
    scores, idx, index_type = top_k(q_emb, doc_emb, TOPK)
    search_ms = (time.time() - t0) / len(qids) * 1000
    doc_ids = list(corpus)
    run = {q: [(doc_ids[j], float(s)) for j, s in zip(idx[i], scores[i])] for i, q in enumerate(qids)}

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(run, open(RUN_DIR / f"{name}_dense_{key}.json", "w"))

    print(f"\n===== {name}: dense / {key} =====")
    print(f"model {MODELS[key]['name']} | dim {doc_emb.shape[1]} | max_seq_len {max_len} | device {device}")
    print(f"index: {index_type} | collection encode time {enc_s:.0f}s | avg search {search_ms:.2f} ms/query")
    print(f"{'split':<6}{'NDCG@10':>9}{'Recall@100':>12}{'MRR@10':>9}{'MAP@100':>10}")
    for part in ("val", "test"):
        pq = per_query_metrics(run, {q: qrels[q] for q in split[part]})
        json.dump(pq, open(METRIC_DIR / f"{name}_dense_{key}_{part}.json", "w"))
        m = mean_metrics(pq)
        print(f"{part:<6}{m['ndcg@10']:>9.4f}{m['recall@100']:>12.4f}{m['mrr@10']:>9.4f}{m['map@100']:>10.4f}")
    bm25 = METRIC_DIR / f"{name}_bm25_test.json"
    if bm25.exists():
        m = mean_metrics(json.load(open(bm25)))
        print(f"{'BM25':<6}{m['ndcg@10']:>9.4f}{m['recall@100']:>12.4f}{m['mrr@10']:>9.4f}{m['map@100']:>10.4f}   <- test, for comparison")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus"])
    ap.add_argument("--models", nargs="+", default=["minilm"], choices=list(MODELS))
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    for ds in args.datasets:
        for mk in args.models:
            run_one(ds, mk, args.batch_size)
