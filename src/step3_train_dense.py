"""Lab 11: masked in-batch contrastive fine-tuning, then exact dense retrieval."""
import argparse, random, time, shutil
from pathlib import Path
import numpy as np
from project_utils import *
from step3_dense import top_k, run_one, EMB_DIR


def train(name,args):
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from transformers import get_linear_schedule_with_warmup
    seed_all(); device = 'cuda' if torch.cuda.is_available() else 'cpu'
    corpus, queries, split, qrels = dataset(name)
    pairs = training_pairs(corpus,qrels['train'],args.max_train_queries,args.positives_per_query)
    if not pairs: raise ValueError('No training pairs')
    positives = {q:{d for d,s in r.items() if s>0} for q,r in qrels['train'].items()}
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device=device)
    model.max_seq_length=256
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    steps=args.epochs*((len(pairs)+args.batch_size-1)//args.batch_size)
    scheduler=get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
    docs=list(corpus); texts={d:doc_text(corpus[d]) for d in docs}; val=split['val']
    target=CHECKPOINTS/f'{name}_dense'; target.parent.mkdir(parents=True,exist_ok=True)
    history=[]; step_history=[]; best=-1.; best_epoch=0; start=time.perf_counter(); rng=random.Random(SEED)
    print(f'{name}: dense fine-tuning, {len(pairs)} pairs / {len(set(q for q,_ in pairs))} queries on {device}',flush=True)
    def emb(text):
        features={k:v.to(device) if torch.is_tensor(v) else v
        for k,v in model.tokenize(text).items()}
        return F.normalize(model(features)['sentence_embedding'].float(),dim=-1)
    for epoch in range(1,args.epochs+1):
        model.train(); rng.shuffle(pairs); losses=[]
        for off in range(0,len(pairs),args.batch_size):
            batch=pairs[off:off+args.batch_size]; qs,ds=zip(*batch)
            if len(batch)<2: continue
            opt.zero_grad(set_to_none=True)
            qe=emb([queries[q] for q in qs]); de=emb([texts[d] for d in ds]); logits=20*(qe@de.T)
            # Mask every other known positive; retain the designated diagonal target.
            mask=torch.tensor([[i!=j and d in positives[q] for j,d in enumerate(ds)] for i,q in enumerate(qs)],device=device)
            logits=logits.masked_fill(mask,-1e4)
            loss=F.cross_entropy(logits,torch.arange(len(batch),device=device)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); scheduler.step(); losses.append(float(loss.detach())); step_history.append({"step":len(step_history)+1,"epoch":epoch,"loss":losses[-1]})
            if len(losses)%20==0: print(f'  epoch {epoch} step {len(losses)} loss {losses[-1]:.4f}',flush=True)
        model.eval()
        de=model.encode([texts[d] for d in docs],batch_size=args.encode_batch,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True)
        qe=model.encode([queries[q] for q in val],batch_size=args.encode_batch,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True)
        scores,idx,_=top_k(qe,de,100); run={q:[(docs[j],float(s)) for j,s in zip(idx[i],scores[i])] for i,q in enumerate(val)}
        m,_=evaluate(run,qrels['val']); row={'epoch':epoch,'loss':float(np.mean(losses)) if losses else 0.0,**m}; history.append(row)
        print(f'  epoch {epoch}: loss={row["loss"]:.4f}, val nDCG@10={m["ndcg@10"]:.4f}',flush=True)
        if m['ndcg@10']>best:
            best=m['ndcg@10']; best_epoch=epoch
            if target.exists(): shutil.rmtree(target)
            model.save(str(target))
    write_csv(ROOT/'training'/f'{name}_dense_history.csv',history)
    write_csv(ROOT/'training'/f'{name}_dense_steps.csv',step_history)
    write_json(ROOT/'training'/f'{name}_dense_config.json',{'seed':SEED,'model':'all-MiniLM-L6-v2','loss':'masked in-batch MNRL scale 20','lr':args.lr,'epochs':args.epochs,'best_trained_epoch':best_epoch,'val_ndcg':best,'batch_size':args.batch_size,'max_len':256,'warmup_fraction':.1,'max_train_queries':args.max_train_queries,'positives_per_query':args.positives_per_query,'training_pairs':len(pairs),'training_queries':len(set(q for q,d in pairs)),'device':device,'elapsed_seconds_including_validation':time.perf_counter()-start})
    del model,opt,scheduler
    if device=='cuda': torch.cuda.empty_cache()
    (EMB_DIR/f'{name}_minilm_ft.npz').unlink(missing_ok=True)
    run_one(name,'minilm_ft',args.encode_batch)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--datasets',nargs='+',default=['scifact','nfcorpus']); p.add_argument('--epochs',type=int,default=2); p.add_argument('--lr',type=float,default=2e-5); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--encode-batch',type=int,default=64); p.add_argument('--max-train-queries',type=int,default=800,help='0 means all'); p.add_argument('--positives-per-query',type=int,default=2,help='0 means all'); a=p.parse_args()
    if min(a.epochs,a.batch_size,a.encode_batch)<1 or a.batch_size<2: p.error('positive epochs and batch sizes; training batch >=2')
    for ds in a.datasets: train(ds,a)
