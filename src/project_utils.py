"""Shared I/O, fixed data splits and ranking evaluation."""
import csv
import json
import random
from pathlib import Path
import numpy as np
from metrics import per_query_metrics, mean_metrics
from step1_load_data import DATA_DIR, find_dataset, load_corpus, load_queries, load_qrels

ROOT = Path('results')
RUNS = ROOT / 'runs'
METRICS = ROOT / 'metrics'
CHECKPOINTS = ROOT / 'checkpoints'
SEED = 42
KEYS = ['ndcg@10', 'recall@100', 'mrr@10', 'map@100']

def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False)
    tmp.replace(path)

def write_csv(path, rows):
    if not rows: return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def dataset(name):
    folder = find_dataset(name)
    corpus, queries = load_corpus(folder), load_queries(folder)
    split = read_json(DATA_DIR / 'splits' / f'{name}.json')
    train = load_qrels(folder, 'train') or {}
    dev = load_qrels(folder, 'dev') or {}
    test = load_qrels(folder, 'test') or {}
    qrels = {'train': {q: train[q] for q in split['train']},
             'val': {q: (dev if dev else train)[q] for q in split['val']},
             'test': {q: test[q] for q in split['test']}}
    sets = [set(split[k]) for k in ('train','val','test')]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]), 'Split overlap'
    for k, rel in qrels.items():
        assert all(q in queries for q in rel), f'Missing query in {k}'
        assert all(d in corpus for r in rel.values() for d in r), f'Missing judged document in {k}'
    return corpus, queries, split, qrels

def doc_text(doc):
    return (doc['title'] + ' ' + doc['text']).strip()

def training_pairs(corpus, train_qrels, max_queries=800, positives_per_query=2, seed=SEED):
    rng = random.Random(seed)
    qids = sorted(q for q,r in train_qrels.items() if any(s>0 and d in corpus for d,s in r.items()))
    if max_queries and len(qids)>max_queries: qids = sorted(rng.sample(qids, max_queries))
    pairs = []
    for q in qids:
        positives = sorted(d for d,s in train_qrels[q].items() if s>0 and d in corpus)
        if positives_per_query and len(positives)>positives_per_query:
            positives = rng.sample(positives, positives_per_query)
        pairs.extend((q,d) for d in positives)
    return pairs

def seed_all(seed=SEED):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def evaluate(run, qrels):
    assert set(qrels).issubset(run), 'Missing query rankings'
    for q in qrels:
        ids = [d for d,_ in run[q]]
        assert len(ids)==len(set(ids)), f'Duplicate documents: {q}'
    pq = per_query_metrics(run,qrels)
    return mean_metrics(pq), pq

def save_run(name, tag, run, qrels):
    write_json(RUNS / f'{name}_{tag}.json', run)
    # Strictly descending rank scores preserve the exact saved ordering even for ties.
    path = ROOT/'trec'/f'{name}_{tag}.trec'; path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,'w',encoding='utf-8') as f:
        for q,lst in run.items():
            for rank,(d,_) in enumerate(lst,1):
                f.write(f'{q} Q0 {d} {rank} {len(lst)-rank+1} {tag}\n')
    out = {}
    for part in ('val','test'):
        out[part], pq = evaluate(run,qrels[part])
        write_json(METRICS/f'{name}_{tag}_{part}.json',pq)
    return out
