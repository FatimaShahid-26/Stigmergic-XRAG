import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from stigmergic_xrag.prediction.artifacts import InferenceArtifacts
from stigmergic_xrag.prediction.features import ORIGINAL_FEATURES
from stigmergic_xrag.prediction.retrieval import HistoricalRetriever
from stigmergic_xrag.prediction.optimizer import StigmergicOptimizer


def main():
    source = ROOT / '../../Stigmergic-XRAG/data/processed/primary_2013/original_features_raw.csv'
    refs = ROOT / '../../Stigmergic-XRAG_Reproduction/results/revised_evaluation'
    raw = pd.read_csv(source).set_index('company_id')
    contexts = pd.read_csv(refs / 'revised_selected_contexts.csv').query('method == "Revised_ACO"')
    metrics = pd.read_csv(refs / 'revised_optimization_results.csv').query('method == "Revised_ACO"').set_index('query_id')
    assert len(metrics) == 58 and metrics.index.is_unique and len(contexts) == 580
    artifacts = InferenceArtifacts()
    retriever = HistoricalRetriever(artifacts)
    optimizer = StigmergicOptimizer(artifacts)
    exact = scores = labels = overlap = 0
    maximum = 0.
    all_diffs = []
    for query_id, expected in metrics.iterrows():
        target = raw.loc[query_id]
        retrieval = retriever.retrieve_raw(target[ORIGINAL_FEATURES].to_numpy(dtype=float), target.prediction_date, exclude_company_id=query_id)
        result = optimizer.optimize(retrieval, seed=int(expected.seed))
        ref = contexts[contexts.query_id.eq(query_id)].sort_values('context_position')
        assert len(ref)==10 and ref.candidate_id.is_unique
        ids = result.peers.company_id.tolist()
        matched = ids == ref.candidate_id.tolist()
        exact += matched
        overlap += len(set(ids) & set(ref.candidate_id))
        actual = result.summary()
        keys = ['fitness','relevance','diversity','quality','contrastive']
        a = np.array([actual[k] for k in keys]); b = expected[keys].to_numpy(dtype=float)
        score_match = np.allclose(a,b,rtol=1e-8,atol=1e-10)
        scores += score_match
        maximum = max(maximum, float(np.max(np.abs(a-b))))
        label_match = matched and result.peers.label.tolist() == ref.candidate_label.tolist() and actual['failure_peers'] == expected.failure_peers
        labels += label_match
        if not (matched and score_match and label_match):
            all_diffs.append(query_id)
            print(f'REVIEW {query_id}: ordered={matched}, scores={score_match}, labels={label_match}', flush=True)
    print(f'Exact ordered contexts: {exact}/58')
    print(f'Matching peer identities: {overlap}/580')
    print(f'Fitness and component matches: {scores}/58')
    print(f'Ordered label matches: {labels}/58')
    print(f'Maximum component/fitness difference: {maximum:.12e}')
    print('API calls: 0')
    if all_diffs:
        raise SystemExit('REVIEW REQUIRED: ' + ', '.join(all_diffs))
    print('PASS: REVISED ACO MATCHES SAVED RESEARCH')

if __name__ == '__main__':
    main()
