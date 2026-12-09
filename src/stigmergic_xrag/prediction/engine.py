from pathlib import Path
import numpy as np
from .features import build_startup_features
from .artifacts import InferenceArtifacts
from .retrieval import HistoricalRetriever
from .optimizer import StigmergicOptimizer
from .serialization import load_system_prompt, build_messages
from .cache import PredictionCache
from .llm_client import GeminiClient, LLMUnavailable

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class PredictionEngine:
    def __init__(self, artifact_dir=None, cache_dir=None, prompt_path=None, llm=None):
        self.artifacts = InferenceArtifacts(artifact_dir)
        self.retriever = HistoricalRetriever(self.artifacts)
        self.optimizer = StigmergicOptimizer(self.artifacts)
        self.system_prompt = load_system_prompt(prompt_path)
        self.llm = llm if llm is not None else GeminiClient(PredictionCache(
            cache_dir or PROJECT_ROOT / 'artifacts/prediction_cache'))

    def predict(self, startup, use_llm=False):
        features = build_startup_features(startup)
        retrieval = self.retriever.retrieve(features)
        optimized = self.optimizer.optimize(retrieval)
        messages = build_messages(features.to_dict(), optimized.peers, self.system_prompt)
        import json
        payload = json.loads(messages[1]['content'])
        classifier = self.artifacts.weighted_lr
        label = int(classifier.predict(retrieval.target_features)[0])
        success_index = list(classifier.classes_).index(1)
        score = float(classifier.predict_proba(retrieval.target_features)[0, success_index])
        baseline = {'method': 'Expanded_Weighted_LR', 'prediction': 'SUCCESS' if label else 'FAILURE',
                    'success_score': score, 'score_note': 'Class-weighted model score; not a calibrated real-world probability.'}
        warnings = list(features.warnings)
        outside = np.flatnonzero((retrieval.target_features[0] < 0) | (retrieval.target_features[0] > 1))
        if len(outside):
            from .features import ORIGINAL_FEATURES
            warnings.append('Outside training feature range: ' + ', '.join(ORIGINAL_FEATURES[i] for i in outside))
        warnings.extend(['Research prototype: conditional acquisition/IPO versus closure within 36 months; operating/unresolved startups are excluded.',
                         'Historical training outcomes end in 2009; source snapshot is from 2013. Modern startup performance is unvalidated.',
                         'Inputs must represent the original 12-month observation window after first dated funding; the application does not independently verify that window.',
                         'Citation validation checks identifiers, not factual grounding.'])
        result = {'prediction': baseline['prediction'], 'prediction_source': 'local_weighted_lr',
                  'llm': None, 'llm_error': None, 'api_requests': 0,
                  'baseline': baseline, 'warnings': warnings, 'features': features.to_dict(),
                  'retrieval': retrieval.summary(), 'optimization': optimized.summary(),
                  'convergence': [float(x) for x in optimized.convergence],
                  'evidence': [{**peer, 'candidate_rank': int(row.candidate_rank),
                                'relevance': float(row.relevance), 'quality': float(row.evidence_quality)}
                               for peer, row in zip(payload['historical_peers'], optimized.peers.itertuples(index=False))]}
        if use_llm:
            try:
                response = self.llm.predict(messages, [p['evidence_id'] for p in payload['historical_peers']])
                result.update(prediction=response['prediction']['prediction'], prediction_source='revised_aco_llm',
                              llm=response, api_requests=response['api_requests'])
            except LLMUnavailable as exc:
                result.update(llm_error=str(exc), api_requests=exc.requests)
        return result
