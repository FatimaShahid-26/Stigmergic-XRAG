import hashlib
import json
from pathlib import Path
import pandas as pd

FEATURE_LABELS = {
    'total_funding': 'Documented funding (USD)',
    'funding_rounds': 'Recorded funding rounds',
    'company_age': 'Company age (years)',
    'funding_velocity': 'Documented funding per year (USD)',
    'milestones': 'Recorded milestones',
    'milestone_velocity': 'Recorded milestones per year',
    'relationships': 'Recorded relationships',
    'relationship_density': 'Unique recorded people per year',
}
COUNT_FEATURES = {'funding_rounds', 'milestones', 'relationships'}
PROMPT_SHA256 = '5eccb21095937e0e0dc4414de6fe8977e37870abc42144a4d28a4c5d90d1961f'
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_system_prompt(path=None):
    prompt = Path(path or PROJECT_ROOT / 'configs/system_prompt.txt').read_text(encoding='utf-8')
    if hashlib.sha256(prompt.encode('utf-8')).hexdigest() != PROMPT_SHA256:
        raise ValueError('System prompt differs from the frozen research prompt')
    return prompt


def format_feature_value(feature, value):
    if pd.isna(value):
        return None
    if feature in COUNT_FEATURES:
        return int(value)
    return round(float(value), 4)


def company_evidence(row):
    evidence = {label: format_feature_value(feature, row[feature])
                for feature, label in FEATURE_LABELS.items()}
    evidence['Funding amount disclosure fraction'] = round(float(row['funding_amount_coverage']), 4)
    return evidence


def build_messages(target, peers, system_prompt):
    if len(peers) != 10 or not peers.company_id.is_unique:
        raise ValueError('Expected ten unique historical peers')
    peers = peers.sort_values('context_position')
    evidence = []
    for position, (_, row) in enumerate(peers.iterrows(), 1):
        evidence_id = f'E{position:02d}'
        if row['evidence_id'] != evidence_id or row['label'] not in (0, 1):
            raise ValueError('Invalid evidence identity or label')
        evidence.append({'evidence_id': evidence_id,
                         'features': company_evidence(row),
                         'historical_outcome': 'SUCCESS' if row['label'] == 1 else 'FAILURE'})
    payload = {'target_startup': company_evidence(target), 'historical_peers': evidence}
    return [{'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False, allow_nan=False)}]
