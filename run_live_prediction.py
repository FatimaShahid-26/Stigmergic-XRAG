import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from stigmergic_xrag.prediction.engine import PredictionEngine
from stigmergic_xrag.prediction.features import StartupInput


def main():
    parser = argparse.ArgumentParser(description='Stigmergic-XRAG live prediction smoke test')
    parser.add_argument('--live', action='store_true', help='Allow one external Gemini request on cache miss')
    args = parser.parse_args()
    startup = StartupInput(total_funding=1500000, funding_rounds=2, company_age=3,
                           milestones=4, relationships=8, distinct_people=6,
                           funding_amount_coverage=1.0, prediction_date='2010-06-15')
    result = PredictionEngine().predict(startup, use_llm=args.live)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.live and result['llm'] is None:
        raise SystemExit('Gemini unavailable; displayed result is local ML fallback only')
    print('PASS: LIVE PREDICTION' if args.live else 'PASS: OFFLINE PIPELINE')

if __name__ == '__main__':
    main()
