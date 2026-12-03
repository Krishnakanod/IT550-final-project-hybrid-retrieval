"""
Step 2: BM25 baseline (System S1), implemented from scratch.

    python src/step2_bm25.py                      # scifact + nfcorpus
    python src/step2_bm25.py --datasets scifact

Needs:  pip install nltk     (only for the Porter stemmer; no downloads required)

What it does
  1. Tokenise: lowercase -> split into words -> remove stop-words -> Porter stem.
  2. Build an inverted index and pre-compute every BM25 term contribution.
  3. Retrieve the top-100 documents for every validation and test query.
  4. Save the rankings (needed by the fusion steps later) and print the metrics.

BM25 score of document d for query q:
    sum over query terms t of   IDF(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))
    IDF(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
  k1 = how fast repeated words saturate,  b = how strongly long documents are penalised.
"""
import argparse
import json
import math
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from metrics import mean_metrics, per_query_metrics
from step1_load_data import DATA_DIR, find_dataset, load_corpus, load_qrels, load_queries

K1, B = 1.2, 0.75
TOPK = 100
RUN_DIR = Path("results/runs")
METRIC_DIR = Path("results/metrics")

try:
    from nltk.stem import PorterStemmer
    _stemmer = PorterStemmer()
except ImportError:
    _stemmer = None
    print("WARNING: nltk not installed -> no stemming (scores will be a little lower). "
          "Run: pip install nltk")

STOPWORDS = set("""a about above after again against all am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for from further had has
have having he her here hers herself him himself his how i if in into is it its itself just me more most my
myself no nor not of off on once only or other our ours ourselves out over own same she should so some such
than that the their theirs them themselves then there these they this those through to too under until up
very was we were what when where which while who whom why will with would you your yours yourself
yourselves""".split())


@lru_cache(maxsize=None)
def _stem(word):
    return _stemmer.stem(word) if _stemmer else word


def tokenize(text):
    words = re.findall(r"[^\W_]+", text.lower())
    return [_stem(w) for w in words if w not in STOPWORDS]


class BM25:
    def __init__(self, corpus, k1=K1, b=B):
        self.doc_ids = list(corpus)
        n = len(self.doc_ids)
        tfs = [Counter(tokenize(d["title"] + " " + d["text"])) for d in corpus.values()]
        lengths = np.array([sum(tf.values()) for tf in tfs], dtype=np.float64)
        avgdl = lengths.mean()

        # postings: term -> (doc indices, tf values)
        postings = {}
        for i, tf in enumerate(tfs):
            for term, f in tf.items():
                postings.setdefault(term, ([], []))
                postings[term][0].append(i)
                postings[term][1].append(f)

        # pre-compute the BM25 contribution of every (term, doc) pair once
        self.contrib = {}
        for term, (idx, f) in postings.items():
            idx = np.array(idx)
            f = np.array(f, dtype=np.float64)
            df = len(idx)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            norm = k1 * (1 - b + b * lengths[idx] / avgdl)
            self.contrib[term] = (idx, idf * f * (k1 + 1) / (f + norm))
        self.n = n

    def search(self, query, topk=TOPK):
        scores = np.zeros(self.n)
        for term in sorted(set(tokenize(query))):
            if term in self.contrib:
                idx, c = self.contrib[term]
                scores[idx] += c
        top = np.argsort(-scores, kind="stable")[:topk]
        return [(self.doc_ids[i], float(scores[i])) for i in top if scores[i] > 0]


def run_dataset(name):
    folder = find_dataset(name)
    corpus, queries = load_corpus(folder), load_queries(folder)
    split = json.load(open(DATA_DIR / "splits" / f"{name}.json", encoding="utf-8"))
    qrels = {}
    for s in ("train", "dev", "test"):
        qrels.update(load_qrels(folder, s) or {})

    t0 = time.time()
    index = BM25(corpus)
    t_index = time.time() - t0

    eval_qids = split["val"] + split["test"]       # train queries are not needed for BM25
    t0 = time.time()
    run = {q: index.search(queries[q]) for q in eval_qids}
    t_query = (time.time() - t0) / len(eval_qids)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(run, open(RUN_DIR / f"{name}_bm25.json", "w"))

    print(f"\n===== {name}: BM25 (k1={K1}, b={B}, stemming={'on' if _stemmer else 'off'}) =====")
    print(f"index time {t_index:.1f}s | avg query time {t_query * 1000:.1f} ms | "
          f"vocabulary {len(index.contrib):,} terms")
    print(f"{'split':<6}{'NDCG@10':>9}{'Recall@100':>12}{'MRR@10':>9}{'MAP@100':>10}")
    for part in ("val", "test"):
        pq = per_query_metrics(run, {q: qrels[q] for q in split[part]})
        json.dump(pq, open(METRIC_DIR / f"{name}_bm25_{part}.json", "w"))
        m = mean_metrics(pq)
        print(f"{part:<6}{m['ndcg@10']:>9.4f}{m['recall@100']:>12.4f}{m['mrr@10']:>9.4f}{m['map@100']:>10.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus"])
    for ds in ap.parse_args().datasets:
        run_dataset(ds)
