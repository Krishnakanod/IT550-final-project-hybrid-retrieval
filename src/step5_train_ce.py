"""Lab 12: fine-tune MiniLM cross-encoder with train-only positives/hard negatives."""
import argparse, random, time, shutil
from project_utils import *
from step2_bm25 import BM25

MODEL='cross-encoder/ms-marco-MiniLM-L-6-v2'
MAX_LEN=256

def train(name,args):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    seed_all(); rng=random.Random(SEED); device='cuda' if torch.cuda.is_available() else 'cpu'
    corpus,queries,split,qrels=dataset(name)
    positives=training_pairs(corpus,qrels['train'],args.max_train_queries,args.positives_per_query)
    if not positives: raise ValueError('No training positives')
    known={q:{d for d,s in r.items() if s>0} for q,r in qrels['train'].items()}
    docs=list(corpus); texts={d:doc_text(corpus[d]) for d in docs}; bm=BM25(corpus)
    hard={q:[d for d,_ in bm.search(queries[q],50) if d not in known[q]] for q in sorted({q for q,_ in positives})}
    rows=[]; nh=nr=0
    for q,d in positives:
        rows.append((q,d,1.)); negs=rng.sample(hard[q],min(args.hard_negatives,len(hard[q])))
        rows.extend((q,n,0.) for n in negs); nh+=len(negs)
        available=[n for n in docs if n not in known[q] and n not in negs]
        negs=rng.sample(available,min(args.random_negatives,len(available))); rows.extend((q,n,0.) for n in negs); nr+=len(negs)
    tokenizer=AutoTokenizer.from_pretrained(MODEL); model=AutoModelForSequenceClassification.from_pretrained(MODEL).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    steps=args.epochs*((len(rows)+args.batch_size-1)//args.batch_size); scheduler=get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
    start=time.perf_counter(); history=[]; step_history=[]
    print(f'{name}: CE fine-tuning on {device}: {len(positives)} positives, {nh} hard negatives, {nr} random negatives',flush=True)
    for epoch in range(1,args.epochs+1):
        rng.shuffle(rows); model.train(); losses=[]
        for off in range(0,len(rows),args.batch_size):
            batch=rows[off:off+args.batch_size]; qs,ds,labels=zip(*batch)
            inp=tokenizer([queries[q] for q in qs],[texts[d] for d in ds],padding=True,truncation=True,max_length=MAX_LEN,return_tensors='pt').to(device)
            opt.zero_grad(set_to_none=True); logits=model(**inp).logits.reshape(-1).float()
            loss=F.binary_cross_entropy_with_logits(logits,torch.tensor(labels,device=device)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); scheduler.step(); losses.append(float(loss.detach())); step_history.append({"step":len(step_history)+1,"epoch":epoch,"loss":losses[-1]})
            if len(losses)%25==0: print(f'  epoch {epoch} step {len(losses)} loss {losses[-1]:.4f}',flush=True)
        history.append({'epoch':epoch,'loss':float(np.mean(losses))}); print(history[-1],flush=True)
    target=CHECKPOINTS/f'{name}_ce'; target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists(): shutil.rmtree(target)
    model.save_pretrained(target); tokenizer.save_pretrained(target)
    write_csv(ROOT/'training'/f'{name}_ce_history.csv',history)
    write_csv(ROOT/'training'/f'{name}_ce_steps.csv',step_history)
    write_json(ROOT/'training'/f'{name}_ce_config.json',{'seed':SEED,'model':MODEL,'loss':'BCEWithLogits','lr':args.lr,'epochs':args.epochs,'checkpoint_policy':'fixed training budget; compare with epoch 0 on validation','batch_size':args.batch_size,'max_len':MAX_LEN,'warmup_fraction':.1,'training_queries':len(set(q for q,d in positives)),'positive_pairs':len(positives),'hard_negatives':nh,'random_negatives':nr,'max_train_queries':args.max_train_queries,'positives_per_query':args.positives_per_query,'device':device,'training_seconds':time.perf_counter()-start})

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--datasets',nargs='+',default=['scifact','nfcorpus']); p.add_argument('--epochs',type=int,default=1); p.add_argument('--lr',type=float,default=5e-6); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--max-train-queries',type=int,default=800); p.add_argument('--positives-per-query',type=int,default=2); p.add_argument('--hard-negatives',type=int,default=2); p.add_argument('--random-negatives',type=int,default=1); a=p.parse_args()
    if min(a.epochs,a.batch_size)<1: p.error('positive epochs and batch size required')
    for ds in a.datasets: train(ds,a)
