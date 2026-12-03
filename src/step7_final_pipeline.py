"""Lab 13 only here: deploy validation-selected hybrid with FAISS HNSW."""
import argparse,time
from project_utils import *
from step2_bm25 import BM25
from step3_dense import EMB_DIR,load_model,MAX_SEQ_LEN
from step4_fusion import rrf,weighted,RRF_C
from step6_compare import Scorer,rerank

def run(name,args):
    import faiss
    faiss.omp_set_num_threads(1)
    corpus,queries,split,qrels=dataset(name)
    selection=read_json(ROOT/f'{name}_selection.json'); selected=selection['best_hybrid']; base=selected['base']; ce=selected['reranker']
    fusion,key=base.split('_',1); tuning=read_json(ROOT/'tuning'/f'{name}_{key}_fusion.json'); alpha=tuning['best_alpha']
    z=np.load(EMB_DIR/f'{name}_{key}.npz'); docs=list(z['doc_ids']); qids=list(z['q_ids']); qpos={q:i for i,q in enumerate(qids)}
    assert docs==list(corpus),'Embedding/corpus order mismatch'
    de=np.ascontiguousarray(z['doc_emb'],dtype=np.float32); qe=np.ascontiguousarray(z['q_emb'],dtype=np.float32)
    t=time.perf_counter(); index=faiss.IndexHNSWFlat(de.shape[1],32,faiss.METRIC_INNER_PRODUCT); index.hnsw.efConstruction=200; index.add(de); index.hnsw.efSearch=args.ef_search; build=time.perf_counter()-t
    out=ROOT/'final'/name; out.mkdir(parents=True,exist_ok=True); faiss.write_index(index,str(out/'hnsw.faiss')); write_json(out/'doc_ids.json',docs)
    bm=BM25(corpus); texts={d:doc_text(x) for d,x in corpus.items()}; scorer=Scorer(name,ce,args.batch_size) if ce!='none' else None
    def fuse(b,d): return rrf([b,d],c=RRF_C) if fusion=='rrf' else weighted(b,d,alpha)
    def search(vec):
        scores,ids=index.search(np.ascontiguousarray(vec.reshape(1,-1),dtype=np.float32),100)
        return [(docs[int(j)],float(s)) for j,s in zip(ids[0],scores[0]) if j>=0]
    exact=read_json(RUNS/f'{name}_dense_{key}.json'); runs={}; fidelity=[]; search_ms=[]
    for i,q in enumerate(qids,1):
        t=time.perf_counter(); dense=search(qe[qpos[q]]); search_ms.append((time.perf_counter()-t)*1000)
        if q in qrels['test']: fidelity.append(len({d for d,_ in dense}&{d for d,_ in exact[q]})/min(100,len(docs)))
        candidates=fuse(bm.search(queries[q]),dense)
        if scorer: candidates=rerank(candidates,scorer.score(queries[q],{d:texts[d] for d,_ in candidates}))
        runs[q]=candidates
        if i%50==0: print(f'{name} final: {i}/{len(qids)}',flush=True)
    m=save_run(name,'final_hnsw',runs,qrels)
    # Live uncached timings on a small predetermined test-query sample; not used for selection.
    live=[]
    if args.latency_sample or args.query:
        model,device=load_model(key,MAX_SEQ_LEN,name)
        def live_query(text):
            vec=model.encode([text],normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)[0]
            cand=fuse(bm.search(text),search(vec))
            if scorer: cand=rerank(cand,dict(zip([d for d,_ in cand],scorer.predict(text,[texts[d] for d,_ in cand]))))
            return cand
        sample=split['test'][:args.latency_sample]
        if sample: live_query(queries[sample[0]]) # warmup
        for q in sample:
            t=time.perf_counter(); live_query(queries[q]); live.append((time.perf_counter()-t)*1000)
        if args.query:
            print('\nLIVE QUERY:',args.query)
            for i,(d,s) in enumerate(live_query(args.query)[:10],1): print(f'{i}. {d} {s:.4f} {corpus[d]["title"] or texts[d][:100]}')
    result={'dataset':name,'selected_system':selected['id'],'base':base,'reranker':ce,'selection_complete':selection['complete_21_systems'],'fusion':fusion,'alpha_bm25':alpha if fusion=='weighted' else None,'rrf_c':RRF_C if fusion=='rrf' else None,'index':'HNSW','M':32,'efConstruction':200,'efSearch':args.ef_search,'build_seconds':build,'index_bytes':(out/'hnsw.faiss').stat().st_size,'test_ann_overlap_at100':float(np.mean(fidelity)),'offline_search_mean_ms':float(np.mean(search_ms)),'offline_search_p95_ms':float(np.percentile(search_ms,95)),'latency_sample_n':len(live),'live_avg_ms':float(np.mean(live)) if live else None,'live_p95_ms':float(np.percentile(live,95)) if live else None,'metrics':m}
    write_json(out/'summary.json',result); write_json(out/'top10_test.json',{q:runs[q][:10] for q in split['test']}); print(result,flush=True)
    if scorer: scorer.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--datasets',nargs='+',default=['scifact','nfcorpus']); p.add_argument('--ef-search',type=int,default=256); p.add_argument('--batch-size',type=int,default=32); p.add_argument('--latency-sample',type=int,default=10); p.add_argument('--query'); a=p.parse_args()
    if a.ef_search<100: p.error('efSearch must be at least 100 for top-100 retrieval')
    for ds in a.datasets: run(ds,a)
