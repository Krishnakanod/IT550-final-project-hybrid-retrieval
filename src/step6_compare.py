"""Run the 21-system comparison. CE scores shared across candidate sources via SQLite."""
import argparse, hashlib, sqlite3, time
from project_utils import *
from step5_train_ce import MODEL, MAX_LEN

BASES=['bm25','dense_minilm','dense_minilm_ft','rrf_minilm','rrf_minilm_ft','weighted_minilm','weighted_minilm_ft']
LABELS=['BM25','Pretrained dense','Fine-tuned dense','BM25 + pretrained dense (RRF)','BM25 + fine-tuned dense (RRF)','BM25 + pretrained dense (weighted)','BM25 + fine-tuned dense (weighted)']
CE_TYPES=['none','pretrained','finetuned']

def system_id(base,ce): return f'S{1+BASES.index(base)+7*CE_TYPES.index(ce):02d}'

def ce_path(name,ce):
    path=CHECKPOINTS/f'{name}_ce'
    if ce=='finetuned' and not path.exists(): raise FileNotFoundError(f'Train CE first: {path}')
    return str(path) if ce=='finetuned' else MODEL

class Scorer:
    def __init__(self,name,ce,batch_size=32):
        self.path=ce_path(name,ce); self.batch_size=batch_size; self.model=None
        h=hashlib.sha256(self.path.encode()+str(MAX_LEN).encode())
        if ce=='finetuned':
            for p in sorted(Path(self.path).rglob('*')):
                if p.is_file(): h.update(p.name.encode()+str(p.stat().st_mtime_ns).encode()+str(p.stat().st_size).encode())
        cache=ROOT/'ce_cache'; cache.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(cache/f'{name}_{ce}_{h.hexdigest()[:12]}.sqlite')
        self.db.execute('CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, score REAL)')
    def load(self):
        if self.model is not None: return
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.tokenizer=AutoTokenizer.from_pretrained(self.path)
        self.model=AutoModelForSequenceClassification.from_pretrained(self.path).to(self.device).eval()
        print(f'  CE loaded: {self.path} on {self.device}',flush=True)
    def predict(self,query,docs):
        if not docs: return []
        self.load(); import torch
        values=[]
        with torch.inference_mode():
            for i in range(0,len(docs),self.batch_size):
                batch=docs[i:i+self.batch_size]
                inp=self.tokenizer([query]*len(batch),batch,padding=True,truncation=True,max_length=MAX_LEN,return_tensors='pt').to(self.device)
                values.extend(self.model(**inp).logits.reshape(-1).float().cpu().tolist())
        return values
    def score(self,query,docs):
        # Include actual query and document text in cache key, not just IDs.
        keys={d:hashlib.sha256((query+'\0'+text).encode()).hexdigest() for d,text in docs.items()}
        out={}; missing=[]
        for d,k in keys.items():
            row=self.db.execute('SELECT score FROM scores WHERE key=?',(k,)).fetchone()
            if row is None: missing.append(d)
            else: out[d]=row[0]
        values=self.predict(query,[docs[d] for d in missing])
        with self.db:
            self.db.executemany('INSERT OR REPLACE INTO scores VALUES (?,?)',[(keys[d],v) for d,v in zip(missing,values)])
        out.update(zip(missing,values)); return out
    def close(self):
        self.db.close(); self.model=None
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()

def rerank(lst,scores): return sorted([(d,scores[d]) for d,_ in lst],key=lambda x:(-x[1],x[0]))

def compare(name,args):
    corpus,queries,split,qrels=dataset(name); qids=split['val']+split['test']; texts={d:doc_text(x) for d,x in corpus.items()}
    bases=[b for b in BASES if not args.pretrained_only or not b.endswith('_ft')]
    runs={b:read_json(RUNS/f'{name}_{b}.json') for b in bases}
    rows=[]
    def record(base,ce,run):
        sid=system_id(base,ce); m=save_run(name,sid,run,qrels)
        rows.append({'id':sid,'system':LABELS[BASES.index(base)]+('' if ce=='none' else f' + {ce} CE'),'base':base,'reranker':ce,**{f'val_{k}':m['val'][k] for k in KEYS},**{k:m['test'][k] for k in KEYS}})
        print(f'  {sid} {rows[-1]["system"]}: val nDCG={m["val"]["ndcg@10"]:.4f} | test nDCG={m["test"]["ndcg@10"]:.4f}',flush=True)
    for b in bases: record(b,'none',runs[b])
    for ce in CE_TYPES[1:]:
        if ce not in args.rerankers: continue
        scorer=Scorer(name,ce,args.batch_size); rr={b:{} for b in bases}; start=time.perf_counter()
        for i,q in enumerate(qids,1):
            union=sorted({d for b in bases for d,_ in runs[b][q]})
            scores=scorer.score(queries[q],{d:texts[d] for d in union})
            for b in bases: rr[b][q]=rerank(runs[b][q],scores)
            if i%25==0 or i==len(qids): print(f'{name}/{ce}: {i}/{len(qids)} queries, elapsed {time.perf_counter()-start:.1f}s (includes cache hits)',flush=True)
        scorer.close()
        for b in bases: record(b,ce,rr[b])
    rows.sort(key=lambda x:x['id']); write_csv(ROOT/f'{name}_comparison.csv',rows)
    key=lambda r:(r['val_ndcg@10'],r['val_recall@100'],-int(r['id'][1:]))
    best=max(rows,key=key); hybrid=max((r for r in rows if r['base'].startswith(('rrf','weighted'))),key=key)
    write_json(ROOT/f'{name}_selection.json',{'selection_rule':'highest validation nDCG@10, then Recall@100, then lower system ID','complete_21_systems':len(rows)==21,'best_overall':best,'best_hybrid':hybrid,'all_systems':rows})
    print(f'{name}: best overall={best["id"]}; best hybrid={hybrid["id"]} (validation only)',flush=True)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--datasets',nargs='+',default=['scifact','nfcorpus']); p.add_argument('--rerankers',nargs='*',choices=CE_TYPES[1:],default=CE_TYPES[1:]); p.add_argument('--pretrained-only',action='store_true'); p.add_argument('--batch-size',type=int,default=32); a=p.parse_args()
    for ds in a.datasets: compare(ds,a)
