"""
Step 1: Load BEIR datasets, print statistics, and create the validation split.

Put the downloaded files in the data/ folder, either as
    data/scifact.zip      data/nfcorpus.zip        (the script unzips them), or
    data/scifact/         data/nfcorpus/           (already unzipped)

Run:
    python src/step1_load_data.py                      # scifact + nfcorpus
    python src/step1_load_data.py --datasets scifact   # one dataset only

Only the Python standard library is used.

BEIR folder format:
    corpus.jsonl      one document per line:  {"_id", "title", "text"}
    queries.jsonl     one query per line:     {"_id", "text"}
    qrels/train.tsv   relevance labels:       query-id <tab> corpus-id <tab> score
    qrels/test.tsv    (NFCorpus also has qrels/dev.tsv)
"""
import argparse
import json
import random
import sys
import zipfile
from pathlib import Path

DATA_DIR = Path("data")
SEED = 42            # fixed seed -> the validation split is reproducible
VAL_FRACTION = 0.2   # used only when a dataset has no dev qrels

# avoid UnicodeEncodeError when printing scientific text on a Windows console
if hasattr(sys.stdout, "reconfigure"):      # not available in notebooks / redirected output
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------- locate data ----------
def find_dataset(name):
    folder = DATA_DIR / name
    if not (folder / "corpus.jsonl").exists():
        zip_path = DATA_DIR / f"{name}.zip"
        if not zip_path.exists():
            sys.exit(f"Cannot find {name}. Put {name}.zip or the unzipped {name}/ "
                     f"folder inside: {DATA_DIR.resolve()}")
        print(f"[{name}] unzipping {zip_path}")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA_DIR)
    if not (folder / "corpus.jsonl").exists():
        sys.exit(f"Expected {folder / 'corpus.jsonl'} but it is missing. "
                 f"Check the folder layout inside data/.")
    return folder


# ---------- loaders ----------
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(folder):
    # Title and text are indexed together (the lab says to do this).
    return {d["_id"]: {"title": d.get("title", ""), "text": d.get("text", "")}
            for d in load_jsonl(folder / "corpus.jsonl")}


def load_queries(folder):
    return {q["_id"]: q["text"] for q in load_jsonl(folder / "queries.jsonl")}


def load_qrels(folder, split):
    """Return {query_id: {doc_id: score}} or None if this split does not exist."""
    path = folder / "qrels" / f"{split}.tsv"
    if not path.exists():
        return None
    qrels = {}
    with open(path, encoding="utf-8") as f:
        next(f)  # skip header line
        for line in f:
            if not line.strip():
                continue
            qid, did, score = line.rstrip("\r\n").split("\t")
            qrels.setdefault(qid, {})[did] = int(score)
    return qrels


# ---------- validation split ----------
def make_splits(train, dev, test):
    """Tuning must never touch test labels, so we need a validation set.
    - If the dataset ships a dev split (NFCorpus), use it.
    - Otherwise hold out VAL_FRACTION of the train queries (SciFact)."""
    train_ids = sorted(train)
    if dev:
        return train_ids, sorted(dev), sorted(test)
    rng = random.Random(SEED)
    shuffled = train_ids[:]
    rng.shuffle(shuffled)
    n_val = round(len(shuffled) * VAL_FRACTION)
    return sorted(shuffled[n_val:]), sorted(shuffled[:n_val]), sorted(test)


# ---------- report ----------
def avg_relevant(qrels, ids):
    counts = [sum(1 for s in qrels[q].values() if s > 0) for q in ids]
    return sum(counts) / max(len(counts), 1)


def report(name, corpus, queries, qrels_all, splits):
    train_ids, val_ids, test_ids = splits
    lens = [len((d["title"] + " " + d["text"]).split()) for d in corpus.values()]
    print(f"\n===== {name} =====")
    print(f"documents            : {len(corpus):,}")
    print(f"avg words / document : {sum(lens) / len(lens):.0f}")
    print(f"queries (all)        : {len(queries):,}")
    print(f"train / val / test   : {len(train_ids)} / {len(val_ids)} / {len(test_ids)}")
    print(f"avg relevant docs per test query: {avg_relevant(qrels_all, test_ids):.2f}")
    levels = sorted({s for q in qrels_all.values() for s in q.values()})
    print(f"relevance levels in qrels: {levels}  (binary if only 0/1)")

    # show one example: a test query with a relevant document that exists in the corpus
    for qid in test_ids:
        dids = [d for d, s in qrels_all[qid].items() if s > 0 and d in corpus]
        if dids and qid in queries:
            d = corpus[dids[0]]
            print("\nExample test query :", queries[qid][:200])
            print("A relevant doc     :", (d["title"] + " | " + d["text"])[:300], "...")
            break


def run(name):
    folder = find_dataset(name)
    corpus, queries = load_corpus(folder), load_queries(folder)
    train, dev, test = (load_qrels(folder, s) for s in ("train", "dev", "test"))
    if train is None or test is None:
        sys.exit(f"[{name}] qrels/train.tsv or qrels/test.tsv is missing in {folder}")
    splits = make_splits(train, dev, test)

    # sanity check: no query may appear in two splits
    a, b, c = (set(s) for s in splits)
    assert not (a & b) and not (a & c) and not (b & c), "split overlap!"

    out = DATA_DIR / "splits"
    out.mkdir(exist_ok=True)
    with open(out / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "train": splits[0], "val": splits[1], "test": splits[2]}, f)
    report(name, corpus, queries, {**train, **(dev or {}), **test}, splits)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus"])
    for ds in ap.parse_args().datasets:
        run(ds)
