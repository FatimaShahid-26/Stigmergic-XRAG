import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path('../../Stigmergic-XRAG_Reproduction/results/revised_evaluation/semantic_evaluation/human_review'));p.add_argument('--flat',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args();base=a.base;g=base if a.flat else base/'claim_grounding_evaluation_v2';m=base if a.flat else base/'private';out=a.output or base/'method_grounding_analysis';out.mkdir(parents=True,exist_ok=True)
 paths=[g/'full_claim_assessments.csv',g/'full_response_summary.csv',g/'full_grounding_report.json',m/'private_review_mapping.csv'];c=pd.read_csv(paths[0],keep_default_na=False);s=pd.read_csv(paths[1]);r=json.loads(paths[2].read_text());mp=pd.read_csv(paths[3]);labels=['SUPPORTED','CONTRADICTED','INSUFFICIENT_EVIDENCE','NOT_ASSESSABLE'];names=['supported','contradicted','insufficient_evidence','not_assessable']
 assert len(c)==2928 and len(s)==len(mp)==180 and not c.duplicated(['review_id','claim_id']).any() and s.review_id.is_unique and mp.review_id.is_unique
 assert set(c.review_id)==set(s.review_id)==set(mp.review_id)
 assert r['execution_complete'] and r['evaluation_version']=='grounding_v2' and c.assessment.value_counts().to_dict()==r['assessment_counts']
 assert set(c.evaluator_model)==set(c.returned_model)=={r['evaluator_model']}
 t=pd.crosstab(c.review_id,c.assessment).reindex(columns=labels,fill_value=0);t.columns=names;t['total_claims']=t.sum(axis=1);t['assessable_claims']=t.total_claims-t.not_assessable;t['provisional_faithfulness']=t.supported/t.assessable_claims
 for col in t: assert np.allclose(t[col],s.set_index('review_id').loc[t.index,col],equal_nan=True),col
 assert c.groupby('review_id').cache_key.nunique().eq(1).all()
 assert c.groupby('review_id').boundary_flagged.sum().eq(s.set_index('review_id').boundary_flagged_claims).all()
 assert mp.query_id.nunique()==20 and mp.method.nunique()==9 and not mp.duplicated(['query_id','method']).any() and mp.groupby('query_id').method.nunique().eq(9).all() and mp.groupby('query_id').actual_label.nunique().eq(1).all()
 assert (mp.prediction.eq(mp.actual_label)==mp.prediction_correct).all()
 d=s.merge(mp,on='review_id',validate='one_to_one').rename(columns={'cache_key':'prediction_cache_key'});d['unsupported']=d.contradicted+d.insufficient_evidence;d['fully_supported']=d.unsupported.eq(0)&d.assessable_claims.gt(0);d.to_csv(out/'unblinded_response_scores.csv',index=False)
 c=c.rename(columns={'cache_key':'evaluator_cache_key'}).merge(mp.rename(columns={'cache_key':'prediction_cache_key'}),on='review_id',validate='many_to_one');c.to_csv(out/'unblinded_claim_assessments.csv',index=False)
 pivot=d.pivot(index='query_id',columns='method',values='provisional_faithfulness');assert pivot.notna().all().all();rng=np.random.default_rng(42);idx=rng.integers(0,len(pivot),size=(10000,len(pivot)));rows=[]
 for method,x in d.groupby('method'):
  v=pivot[method].to_numpy();lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975]);den=x.assessable_claims.sum();rows.append(dict(method=method,responses=len(x),claims=x.total_claims.sum(),supported=x.supported.sum(),contradicted=x.contradicted.sum(),insufficient=x.insufficient_evidence.sum(),not_assessable=x.not_assessable.sum(),mean=v.mean(),median=np.median(v),sd=v.std(ddof=1),ci_low=lo,ci_high=hi,pooled=x.supported.sum()/den,contradiction_rate=x.contradicted.sum()/den,insufficient_rate=x.insufficient_evidence.sum()/den,fully_supported=x.fully_supported.mean(),mean_unsupported=x.unsupported.mean(),prediction_accuracy=x.prediction_correct.mean()))
 metrics=pd.DataFrame(rows).sort_values('mean',ascending=False);metrics.to_csv(out/'method_metrics.csv',index=False)
 # Exact paired sign-flip randomization, all 2^20 sign assignments, two sided.
 signs=np.arange(1<<len(pivot),dtype=np.uint32); comparisons=[];ref='Revised_ACO'
 for method in pivot:
  if method==ref:continue
  v=(pivot[ref]-pivot[method]).to_numpy();obs=v.mean();dist=np.zeros(len(signs));
  for j,val in enumerate(v):dist+=np.where((signs>>j)&1,val,-val)
  pval=float(np.mean(np.abs(dist)>=abs(v.sum())-1e-12));lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975]);comparisons.append(dict(reference=ref,comparator=method,mean_difference=obs,ci_low=lo,ci_high=hi,p_exact=pval,paired_dz=obs/v.std(ddof=1) if v.std(ddof=1)>0 else np.nan,wins=int((v>1e-12).sum()),ties=int((abs(v)<=1e-12).sum()),losses=int((v< -1e-12).sum())))
 comp=pd.DataFrame(comparisons).sort_values('p_exact');comp['p_holm']=np.minimum(1,np.maximum.accumulate(comp.p_exact.to_numpy()*np.arange(len(comp),0,-1)));comp.to_csv(out/'paired_comparisons.csv',index=False)
 # Sensitivity: equal weight to claim categories within response, and explanation only.
 sens=[]
 for label,sub in [('all',c),('explanation_only',c[c.response_field=='explanation']),('non_historical_outcome',c[c.claim_category!='HISTORICAL_OUTCOME']),('inference_business_only',c[c.claim_category.isin(['INFERENCE','BUSINESS_ATTRIBUTE'])])]:
  z=sub[sub.assessment!='NOT_ASSESSABLE'].assign(supported_flag=lambda x:x.assessment.eq('SUPPORTED'));v=z.groupby(['query_id','method']).supported_flag.mean().unstack();complete=v.dropna();
  for method in v: sens.append(dict(scope=label,method=method,available_responses=v[method].count(),mean_available=v[method].mean(),complete_paired_companies=len(complete),mean_complete_pairs=complete[method].mean()))
 z=c[c.assessment!='NOT_ASSESSABLE'].assign(supported_flag=lambda x:x.assessment.eq('SUPPORTED'));v=z.groupby(['query_id','method','claim_category']).supported_flag.mean().groupby(level=[0,1]).mean().unstack();
 for method in v:sens.append(dict(scope='equal_category_weight',method=method,available_responses=v[method].count(),mean_available=v[method].mean(),complete_paired_companies=len(v.dropna()),mean_complete_pairs=v.dropna()[method].mean()))
 pd.DataFrame(sens).to_csv(out/'aggregation_sensitivity.csv',index=False)
 z.groupby(['method','claim_category']).supported_flag.agg(['size','mean']).to_csv(out/'category_grounding.csv');d.groupby(['method','prediction_correct']).provisional_faithfulness.agg(['size','mean']).to_csv(out/'grounding_by_prediction_correctness.csv');c[c.assessment=='CONTRADICTED'].to_csv(out/'contradicted_claims.csv',index=False)
 report={'input_sha256':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in paths},'responses':len(d),'companies':d.query_id.nunique(),'methods':d.method.nunique(),'claims':len(c),'mean_response_grounding':d.provisional_faithfulness.mean(),'pooled_grounding':d.supported.sum()/d.assessable_claims.sum(),'fully_supported_responses':int(d.fully_supported.sum()),'companies_by_label':mp.drop_duplicates('query_id').actual_label.value_counts().to_dict(),'bootstrap_replicates':10000,'seed':42,'paired_test':'exact two-sided sign-flip, exchangeability assumed, Holm across eight comparisons to Revised_ACO','human_validation_completed':False,'exploratory':True};(out/'analysis_manifest.json').write_text(json.dumps(report,indent=2));print('PASS: all reconciliation checks');print(json.dumps(report,indent=2));print(metrics.to_string(index=False));print(comp.to_string(index=False));print(pd.DataFrame(sens).pivot(index='method',columns='scope',values='mean_available').to_string());print(c.claim_category.value_counts().to_string());print('Output:',out)
if __name__=='__main__':main()
