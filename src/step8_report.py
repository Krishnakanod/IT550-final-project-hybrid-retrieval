"""Build consolidated CSV, charts, paired deltas and real query examples."""
import argparse,csv,random
from project_utils import *

def analyze(name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    corpus,queries,split,qrels=dataset(name); sel=read_json(ROOT/f'{name}_selection.json'); rows=sel['all_systems']; out=ROOT/'report'/name; out.mkdir(parents=True,exist_ok=True)
    for metric in KEYS:
        fig,ax=plt.subplots(figsize=(11,4)); ax.bar([r['id'] for r in rows],[r[metric] for r in rows]); ax.set_ylim(0,1); ax.set_ylabel(metric); ax.set_title(f'{name}: test {metric}'); fig.tight_layout(); fig.savefig(out/f'{metric.replace("@","_")}.png',dpi=150); plt.close(fig)
    for kind in ('dense','ce'):
        file=ROOT/'training'/f'{name}_{kind}_steps.csv'
        if not file.exists(): continue
        with open(file) as f: hist=list(csv.DictReader(f))
        fig,ax=plt.subplots(); ax.plot([int(r['step']) for r in hist],[float(r['loss']) for r in hist],linewidth=1); ax.set_xlabel('Optimizer step'); ax.set_ylabel('Training loss'); ax.set_title(f'{name}: {kind} training'); fig.tight_layout(); fig.savefig(out/f'{kind}_loss.png',dpi=150); plt.close(fig)
    ids={r['id'] for r in rows}; comparisons=[('S03','S02'),('S04','S01'),('S05','S03'),('S06','S04'),('S07','S05'),('S11','S04'),('S18','S11'),(sel['best_hybrid']['id'],'S01')]; stats=[]
    for a,b in dict.fromkeys(comparisons):
        if a not in ids or b not in ids or a==b: continue
        x=read_json(METRICS/f'{name}_{a}_test.json'); y=read_json(METRICS/f'{name}_{b}_test.json'); rng=np.random.default_rng(SEED)
        for k in KEYS:
            delta=np.array([x[q][k]-y[q][k] for q in sorted(x) if q in y]); samples=rng.choice(delta,(2000,len(delta)),replace=True).mean(axis=1); lo,hi=np.percentile(samples,[2.5,97.5]); stats.append({'system':a,'reference':b,'metric':k,'mean_difference':float(delta.mean()),'ci_low':float(lo),'ci_high':float(hi),'queries':len(delta)})
    write_csv(out/'paired_differences.csv',stats)
    bm=read_json(METRICS/f'{name}_S01_test.json'); dense=read_json(METRICS/f'{name}_S02_test.json'); ranked=sorted(bm,key=lambda q:bm[q]['ndcg@10']-dense[q]['ndcg@10']); qs=list(dict.fromkeys(ranked[:3]+ranked[-3:])); systems=list(dict.fromkeys(['S01','S02',sel['best_hybrid']['id'],sel['best_overall']['id']])); final=ROOT/'final'/name/'summary.json'
    if final.exists(): systems.append('final_hnsw')
    runs={s:read_json(RUNS/f'{name}_{s}.json') for s in systems}; examples=[]
    for q in qs:
        for s in systems:
            for rank,(d,score) in enumerate(runs[s][q][:5],1): examples.append({'query_id':q,'query':queries[q],'system':s,'rank':rank,'document_id':d,'title':corpus[d]['title'],'relevance':qrels['test'][q].get(d,0),'judged':d in qrels['test'][q]})
    write_csv(out/'query_examples.csv',examples)
    # Complementarity of the first-stage candidate sets (before fusion/truncation).
    a=read_json(RUNS/f'{name}_S01.json'); b=read_json(RUNS/f'{name}_S02.json'); coverage=[]
    for q in split['test']:
        pos={d for d,s in qrels['test'][q].items() if s>0}; x={d for d,_ in a[q]}&pos; y={d for d,_ in b[q]}&pos
        coverage.append({'query_id':q,'bm25_only':len(x-y),'dense_only':len(y-x),'both':len(x&y),'neither':len(pos-(x|y))})
    write_csv(out/'candidate_complementarity.csv',coverage)
    return [{'dataset':name,**r} for r in rows]

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--datasets',nargs='+',default=['scifact','nfcorpus']); a=p.parse_args(); all_rows=[]
    for ds in a.datasets: all_rows.extend(analyze(ds))
    write_csv(ROOT/'all_results.csv',all_rows); print('Saved results/all_results.csv and results/report/')
