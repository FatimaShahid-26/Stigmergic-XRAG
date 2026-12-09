import sys
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from stigmergic_xrag.prediction.artifacts import InferenceArtifacts
from stigmergic_xrag.prediction.serialization import build_messages, load_system_prompt


def main():
    source = ROOT / '../../Stigmergic-XRAG/data/processed/primary_2013'
    reference = ROOT / '../../Stigmergic-XRAG_Reproduction/results/revised_evaluation'
    raw = pd.read_csv(source / 'original_features_raw.csv').merge(
        pd.read_csv(source / 'feature_quality_indicators.csv')[['company_id', 'funding_amount_coverage']],
        on='company_id', validate='one_to_one').set_index('company_id')
    historical = InferenceArtifacts().historical.set_index('company_id', drop=False)
    contexts = pd.read_csv(reference / 'revised_selected_contexts.csv')
    prompt = load_system_prompt()
    matched = 0
    mismatches = []
    with (reference / 'revised_request_manifest.jsonl').open(encoding='utf-8') as f:
        for line in f:
            record = json.loads(line)
            if record['method'] != 'Revised_ACO':
                continue
            q = record['query_id']
            context = contexts.loc[(contexts.query_id == q) & (contexts.method == 'Revised_ACO')].sort_values('context_position')
            peers = historical.loc[context.candidate_id.tolist()].copy()
            peers['context_position'] = context.context_position.to_numpy()
            peers['evidence_id'] = context.evidence_id.to_numpy()
            messages = build_messages(raw.loc[q], peers, prompt)
            if messages == record['messages']:
                matched += 1
            else:
                mismatches.append(q)
    print(f'Exact Revised ACO messages: {matched}/58')
    print('Mismatches:', mismatches)
    print('API requests: 0')
    if matched != 58 or mismatches:
        raise SystemExit('FAIL: prompt reconciliation')
    print('PASS: LIVE SERIALIZATION MATCHES RESEARCH')

if __name__ == '__main__':
    main()
