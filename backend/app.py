"""Saved research explorer and opt-in startup inference API."""
import csv
import json
import os
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

BASE = Path(__file__).resolve().parent
DEFAULT_RESULTS = BASE.parent.parent.parent / 'Stigmergic-XRAG_Reproduction' / 'results'
ROOT = Path(os.environ.get('XRAG_RESULTS_DIR', str(DEFAULT_RESULTS))).resolve()
REV = 'revised_evaluation/'
SEM = REV + 'semantic_evaluation/'
HUM = SEM + 'human_review/'
FILES = {
    'metrics': REV + 'final_ml_llm_comparison.csv',
    'llm-metrics': REV + 'final_llm_metrics.csv',
    'optimization': REV + 'revised_context_summary.csv',
    'grounding': HUM + 'method_grounding_analysis/method_metrics.csv',
    'statistics': REV + 'final_paired_bootstrap.csv',
    'grounding-statistics': HUM + 'method_grounding_analysis/paired_comparisons.csv',
    'citations': REV + 'explanation_evaluation/explanation_citation_summary.csv',
}
PRED = REV + 'final_paired_predictions.csv'
EVID = SEM + 'verified_semantic_inputs.jsonl'
REPEAT = HUM + 'grounding_reliability_validation/repeat/reliability_summary.json'
CROSS = HUM + 'grounding_reliability_validation/cross/reliability_summary.json'
app = Flask(__name__, static_folder=None)

def read_csv(rel):
    with (ROOT / rel).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def read_json(rel):
    with (ROOT / rel).open(encoding='utf-8-sig') as f:
        return json.load(f)

def select_fields(row, fields):
    return {key: row.get(key) for key in fields if key in row}

@app.errorhandler(FileNotFoundError)
def missing(exc):
    return jsonify(error='Required research artifact is unavailable. Check XRAG_RESULTS_DIR.'), 503

@app.get('/')
def index():
    return send_from_directory(BASE.parent / 'frontend', 'index.html')

@app.get('/predict')
@app.get('/predict.html')
def predictor_page():
    return send_from_directory(BASE.parent / 'frontend', 'predict.html')

@app.get('/assets/<path:name>')
def assets(name):
    if name not in ('style.css', 'app.js', 'predict.css', 'predict.js'):
        return jsonify(error='Not found'), 404
    return send_from_directory(BASE.parent / 'frontend', name)

@app.get('/api/health')
def health():
    required = [FILES[k] for k in ('metrics','grounding','optimization')] + [PRED,EVID,REPEAT,CROSS]
    missing_files = [p for p in required if not (ROOT / p).is_file()]
    return jsonify(status='ready' if not missing_files else 'missing_artifacts', mode='cached_research_results', missing=missing_files), 200 if not missing_files else 503

@app.get('/api/overview')
def overview():
    p = read_csv(PRED)
    g = read_csv(FILES['grounding'])
    counts = {k: sum(int(float(r[k])) for r in g) for k in ('claims','supported','contradicted','insufficient','not_assessable','responses')}
    assessable = counts['claims'] - counts['not_assessable']
    return jsonify(companies=len({r['query_id'] for r in p}), predictions=len(p), llm_methods=len({r['method'] for r in p}), compared_methods=len(read_csv(FILES['metrics'])), pooled_grounding=counts['supported']/assessable if assessable else None, **counts)

@app.get('/api/tables/<name>')
def table(name):
    if name not in FILES:
        return jsonify(error='Unknown table'), 404
    return jsonify(rows=read_csv(FILES[name]))

@app.get('/api/startups')
def startups():
    p = read_csv(PRED)
    return jsonify(startups=sorted({r['query_id'] for r in p}), methods=sorted({r['method'] for r in p}))

@app.get('/api/prediction')
def prediction():
    q, m = request.args.get('query_id'), request.args.get('method')
    if not q or not m:
        return jsonify(error='query_id and method are required'), 400
    p = next((r for r in read_csv(PRED) if r['query_id']==q and r['method']==m), None)
    if p is None:
        return jsonify(error='No saved prediction for this combination'), 404
    evidence = None
    with (ROOT / EVID).open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r['query_id']) == q and r['method'] == m:
                evidence = select_fields(r, ('target_startup','historical_peers'))
                break
    return jsonify(mode='cached_research_results', prediction=select_fields(p, ('query_id','method','model','prediction','prediction_text','actual_label','explanation','cited_evidence','limitations')), evidence=evidence)

@app.get('/api/reliability')
def reliability():
    return jsonify(repeat=read_json(REPEAT), cross=read_json(CROSS))

from prediction_api import register_prediction_routes
register_prediction_routes(app)

if __name__ == '__main__':
    app.run(host=os.environ.get('XRAG_BIND_HOST','127.0.0.1'), port=int(os.environ.get('XRAG_PORT','5000')), debug=False)
