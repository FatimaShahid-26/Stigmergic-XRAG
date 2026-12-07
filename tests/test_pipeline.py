"""Offline tests only. Synthetic fixtures do not reproduce real Crunchbase results."""
from __future__ import annotations
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
import sys
from contextlib import redirect_stdout
import io

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from stigmergic_xrag.pipeline import ResearchPipeline, ORIGINAL_FEATURES, FUNDING_FEATURES, ORIGINAL_METHODS, REVISED_METHODS, read_jsonl


def write_csv(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(path,index=False)


def write_jsonl(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for record in records:f.write(json.dumps(record,ensure_ascii=False)+'\n')


def fixture(root):
    """Dimension-matched synthetic artifacts, intentionally not research data."""
    root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(21)
    ids=[f'c:{i:04d}' for i in range(1654)]
    # 239 full maturity historical companies; 391 additional observed outcomes.
    # 407 2010 queries; 617 other companies excluded by temporal split.
    groups=[(239,'2006-01-01','2007-02-01','2009-01-01',33),
            (391,'2008-01-01','2009-01-01','2011-01-01',123),
            (407,'2010-02-01','2011-01-01','2013-02-01',220),
            (617,'2009-08-01','2011-02-01','2012-08-01',294)]
    rows=[];offset=0
    for count,pr,out,deadline,n_failure in groups:
        for j in range(count):
            f={name:float(rng.uniform(.1,10)) for name in ORIGINAL_FEATURES}
            for name in ('funding_rounds','milestones','relationships'):f[name]=int(rng.integers(1,8))
            f['total_funding']*=100000
            rows.append(dict(company_id=ids[offset+j],prediction_date=pr,outcome_date=out,outcome_deadline=deadline,label=int(j>=n_failure),**f))
        offset+=count
    frame=pd.DataFrame(rows)
    # Frozen evaluation subset: 33 failures + 25 successes.
    queries=ids[630:1037];eval_ids=queries[:33]+queries[220:245]
    labels=frame.set_index('company_id')['label'].to_dict()
    feat=root/'data/processed/primary_2013'
    write_csv(feat/'original_features_raw.csv',frame)
    funding=frame[['company_id','prediction_date','outcome_date','outcome_deadline','label']].copy()
    for name in FUNDING_FEATURES:funding[name]=frame[name] if name in frame else rng.uniform(.1,10,len(frame))
    write_csv(feat/'funding_features_raw.csv',funding)
    quality=pd.DataFrame({'company_id':ids,'funding_amount_coverage':1.,'valid_age_indicator':1.,'has_milestone_records':1,'has_relationship_records':1,'has_investor_records':1,'investor_round_coverage':1.})
    write_csv(feat/'feature_quality_indicators.csv',quality)
    selected=[];cand=[];opt=[]
    for j,q in enumerate(queries):
        peer_ids=[ids[(j*7+k)%239] for k in range(50)]
        for k,c in enumerate(peer_ids,1):
            cand.append(dict(query_id=q,query_prediction_date='2010-02-01',candidate_id=c,candidate_rank=k,candidate_label=labels[c],candidate_prediction_date='2006-01-01',candidate_outcome_date='2007-02-01',candidate_outcome_deadline='2009-01-01',distance=k/100,similarity=1/(1+k/100)))
        for j_m,m in enumerate(ORIGINAL_METHODS[1:]):
            ctx=peer_ids[j_m:j_m+10]
            for p,c in enumerate(ctx,1):selected.append(dict(query_id=q,method=m,context_position=p,candidate_id=c,candidate_label=labels[c],original_rank=j_m+p,relevance=.9,quality=1.))
            failures=sum(labels[c]==0 for c in ctx)
            opt.append(dict(query_id=q,method=m,fitness=.7,relevance=.8,diversity=.2,quality=1.,contrastive=.9,failure_peers=failures,success_peers=10-failures,runtime_seconds=.01))
    write_csv(root/'results/retrieval/top50_candidates.csv',cand)
    write_csv(root/'results/optimization/selected_contexts.csv',selected)
    write_csv(root/'results/optimization/optimization_results.csv',opt)
    models=['B0_Majority','B1_LogisticRegression','B2_WeightedLogisticRegression','B3_KNN','B4_WeightedKNN','B5_RandomForest','B6_WeightedRandomForest','B7_XGBoost','B8_WeightedXGBoost']
    ml=[]
    for fs in ['original','funding']:
        for p in ['P1','P2','P3']:
            for j_m,m in enumerate(models):
                for j,q in enumerate(queries):
                    prediction=int((j+j_m)%4>0)
                    ml.append(dict(company_id=q,prediction_date='2010-02-01',label=labels[q],feature_set=fs,preprocessing=p,model=m,prediction=prediction,success_probability=.8 if prediction else .2))
    write_csv(root/'results/baselines/all_baseline_predictions.csv',ml)
    interim=root/'results/llm/interim_evaluation';interim.mkdir(parents=True)
    (interim/'interim_query_ids.json').write_text(json.dumps(eval_ids))
    # Re-read CSVs like the historical runtime before constructing prompt hashes.
    # Use exact source serializers, but no API client or calls.
    p=ResearchPipeline(root,root.parent/'fixture_generation_workspace')
    s=p.state;s['original_df']=pd.read_csv(feat/'original_features_raw.csv');s['quality_df']=pd.read_csv(feat/'feature_quality_indicators.csv');s['retrieval_train_metadata']=frame.iloc[:239][['company_id','label']].copy();s['selected_contexts']=pd.DataFrame(selected)
    p._run('evidence_serialization');p._run('original_contexts')
    def record(q,m,j):
        pred=int((j%3)!=0)
        resp=json.dumps(dict(prediction='SUCCESS' if pred else 'FAILURE',explanation='Synthetic explanation',cited_evidence=[] if m=='ZeroShot' else ['E01'],limitations='Synthetic test only'))
        return dict(cache_key=s['get_request_cache_key_v2'](q,m),cache_version=2,query_id=q,method=m,model=s['LLM_MODEL'],status='success',raw_response=resp,finish_reason='stop',**s['parse_llm_response'](resp,m))
    original=[record(q,m,i+j) for i,q in enumerate(eval_ids) for j,m in enumerate(ORIGINAL_METHODS)]
    extra=[record(q,'ZeroShot',i) for i,q in enumerate([q for q in queries if q not in eval_ids][:11])]
    write_jsonl(root/'results/llm/llm_response_cache_v2.jsonl',original+extra)
    write_csv(interim/'interim_paired_predictions.csv',[dict(r,actual_label=labels[r['query_id']]) for r in original])
    revised=[];rc=[];ro=[]
    for j,q in enumerate(eval_ids):
        peers=[ids[(j*9+k)%630] for k in range(50)]
        for pool in ['Expanded_Euclidean','Revised_Predictive']:
            for rank,c in enumerate(peers,1):rc.append(dict(query_id=q,pool=pool,candidate_rank=rank,candidate_id=c,candidate_label=labels[c],candidate_outcome_date=frame.loc[frame.company_id.eq(c),'outcome_date'].iloc[0],standard_similarity=.8,predictive_similarity=.8,ranking_score=.8))
        for j_m,m in enumerate(REVISED_METHODS[3:]):
            # Guaranteed identical and different contexts between revised Greedy and ACO.
            shift=3 if m=='Revised_ACO' or (m=='Revised_Greedy' and j%2==0) else j_m
            ctx=peers[shift:shift+10]
            for k,c in enumerate(ctx,1):revised.append(dict(query_id=q,method=m,context_position=k,evidence_id=f'E{k:02d}',candidate_id=c,candidate_label=labels[c],candidate_rank=shift+k,relevance=.8,quality=1.))
            ro.append(dict(query_id=q,method=m,fitness=.7,relevance=.8,diversity=.2,quality=1.,contrastive=.9,failure_peers=sum(labels[c]==0 for c in ctx),runtime_seconds=.01))
    target=root/'results/revised_evaluation'
    write_csv(target/'revised_selected_contexts.csv',revised);write_csv(target/'revised_candidates.csv',rc);write_csv(target/'revised_optimization_results.csv',ro)
    # Use the same peer serialization as the original notebook.
    for (q,m),group in pd.DataFrame(revised).groupby(['query_id','method']):
        s['context_lookup'][(q,m)]=[dict(evidence_id=f'E{i:02d}',features=s['build_company_evidence'](row.candidate_id),historical_outcome='SUCCESS' if labels[row.candidate_id] else 'FAILURE') for i,row in enumerate(group.sort_values('context_position').itertuples(index=False),1)]
    records=[record(q,m,i+j) for i,q in enumerate(eval_ids) for j,m in enumerate(REVISED_METHODS[3:])]
    write_jsonl(target/'revised_llm_response_cache_v2.jsonl',records)
    return target/'revised_llm_response_cache_v2.jsonl'


class PipelineTests(unittest.TestCase):
    def test_aco_and_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            p=ResearchPipeline(folder,Path(folder)/'out');s=p.state
            p._run('development_algorithms');p._run('evaluation_function')
            rng=np.random.default_rng(4);x=rng.uniform(0,1,(50,8));d=euclidean_distances(x);d=d/(1+d);np.fill_diagonal(d,0)
            graph=dict(candidate_ids=np.array([str(i) for i in range(50)]),labels=np.array([0,1]*25),relevance=rng.uniform(.5,.95,50),quality=rng.uniform(.5,1,50),diversity=d)
            cfg=p.config['tuned_aco']
            a=s['run_development_aco'](graph,cfg,42);b=s['run_development_aco'](graph,cfg,42)
            np.testing.assert_array_equal(a['selected'],b['selected']);self.assertEqual(a['solutions_evaluated'],1500)
            self.assertAlmostEqual(a['fitness'],s['development_context_fitness'](graph,a['selected']),places=10)
            local=s['development_local_search'](graph,a['selected']);self.assertGreaterEqual(local['fitness']+1e-10,a['fitness'])
            self.assertAlmostEqual(s['evaluate_predictions']([0,0,1,1],[0,1,0,1])['macro_f1'],.5)
            batch=s['development_batch_fitness'](graph,np.array([a['selected'],local['selected']]))
            np.testing.assert_allclose(batch,[a['fitness'],local['fitness']],atol=1e-10)

    def test_frozen_prompt_and_full_offline_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'source';out=Path(folder)/'output'
            with redirect_stdout(io.StringIO()):
                cache=fixture(root);original_digest=hashlib.sha256(cache.read_bytes()).hexdigest()
                p=ResearchPipeline(root,out);p.prepare()
                self.assertEqual(hashlib.sha256(p.state['SYSTEM_PROMPT'].encode()).hexdigest(),p.config['prompt_sha256'])
                self.assertEqual(len(p.state['response_cache_v2']),348)
                result=p.complete(api_budget=0);self.assertEqual(result['new_api_attempts'],0)
                import warnings
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore',message='Some regenerated metrics differ')
                    p.evaluate()
                self.assertEqual(p.state['prediction_matrix'].shape,(58,19))
                self.assertEqual(len(p.state['final_paired_bootstrap_df']),13)
                self.assertEqual(len(p.state['final_mcnemar_df']),13)
                self.assertEqual(len(p.state['final_paired_predictions']),522)
                self.assertEqual(hashlib.sha256(cache.read_bytes()).hexdigest(),original_digest)
                self.assertFalse(p.state.get('client'))
                self.assertTrue((out/'results/revised_evaluation/final_llm_metrics.csv').exists())
                self.assertTrue((out/'results/revised_evaluation/final_confidence_intervals.png').exists())
                # Tamper a copied cache response and make sure preparation rejects it.
                records=read_jsonl(out/'results/revised_evaluation/revised_llm_response_cache_v2.jsonl');records[0]['cache_key']='0'*64
                write_jsonl(out/'results/revised_evaluation/revised_llm_response_cache_v2.jsonl',records)
                with self.assertRaises(ValueError):ResearchPipeline(root,out).prepare()

    def test_guard_output_path(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):ResearchPipeline(folder,folder)
            with self.assertRaises(ValueError):ResearchPipeline(folder,Path(folder)/'results/revised_evaluation')

if __name__=='__main__':unittest.main(verbosity=2)
