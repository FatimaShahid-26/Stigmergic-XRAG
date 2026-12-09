"""Opt-in inference endpoints, separate from the saved research explorer."""
import os
import sys
from pathlib import Path
from threading import Lock
from flask import jsonify, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
FIELDS = {'total_funding', 'funding_rounds', 'company_age', 'milestones',
          'relationships', 'distinct_people', 'funding_amount_coverage', 'prediction_date'}


def validate_payload(payload, allow_llm=False):
    from stigmergic_xrag.prediction.features import StartupInput, build_startup_features
    if not isinstance(payload, dict):
        raise ValueError('Expected a JSON object.')
    allowed = FIELDS | ({'use_llm'} if allow_llm else set())
    if set(payload) - allowed or FIELDS - set(payload):
        raise ValueError('Missing or unexpected fields. Required: ' + ', '.join(sorted(FIELDS)))
    live = payload.get('use_llm', False)
    if type(live) is not bool:
        raise ValueError('use_llm must be a JSON boolean.')
    startup = StartupInput(**{k: payload[k] for k in FIELDS})
    features = build_startup_features(startup)
    return startup, features, live


def register_prediction_routes(app):
    engine = None
    lock = Lock()

    def get_engine():
        nonlocal engine
        # Called under lock; failed initialization can be retried later.
        if engine is None:
            from stigmergic_xrag.prediction.engine import PredictionEngine
            engine = PredictionEngine(
                artifact_dir=os.getenv('XRAG_INFERENCE_DIR') or None,
                cache_dir=os.getenv('XRAG_PREDICTION_CACHE_DIR') or None,
                prompt_path=os.getenv('XRAG_PROMPT_PATH') or None)
        return engine

    def unavailable():
        app.logger.warning('Prediction engine unavailable; inspect local configuration.')
        return jsonify(error='Prediction service unavailable. Check local inference artifacts and configuration.'), 503

    @app.get('/api/models')
    def prediction_models():
        return jsonify(methods=[
            {'id': 'local_weighted_lr', 'name': 'Expanded weighted logistic regression', 'external_api': False},
            {'id': 'revised_aco_llm', 'name': 'Revised ACO + Gemini', 'external_api': True, 'model': 'gemini-3.5-flash-lite'}],
            default='local_weighted_lr', prediction_horizon_months=36,
            scope='Conditional acquisition/IPO versus documented closure; unresolved outcomes excluded.')

    @app.get('/api/prediction-health')
    def prediction_health():
        try:
            with lock:
                current = get_engine()
                return jsonify(status='ready', artifacts=current.artifacts.summary(),
                               gemini_key_configured=bool(current.llm.api_key), gemini_connectivity='not_checked')
        except Exception:
            return unavailable()

    @app.post('/api/validate-input')
    def validate_startup_input():
        if not request.is_json:
            return jsonify(error='Content-Type must be application/json.'), 415
        try:
            _, features, _ = validate_payload(request.get_json(silent=True))
            return jsonify(valid=True, features=features.to_dict())
        except (ValueError, TypeError, OverflowError) as exc:
            return jsonify(valid=False, error=str(exc)), 400
        except Exception:
            return unavailable()

    @app.post('/api/predict')
    def predict_startup():
        if not request.is_json:
            return jsonify(error='Content-Type must be application/json.'), 415
        try:
            startup, _, live = validate_payload(request.get_json(silent=True), allow_llm=True)
        except (ValueError, TypeError, OverflowError) as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            return unavailable()
        try:
            # Serialize inference to prevent duplicate requests in this process.
            with lock:
                result = get_engine().predict(startup, use_llm=live)
            return jsonify(result)
        except Exception:
            return unavailable()
