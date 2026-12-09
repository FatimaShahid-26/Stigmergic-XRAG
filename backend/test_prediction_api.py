import unittest
from unittest.mock import patch, MagicMock
from flask import Flask
from prediction_api import register_prediction_routes

PAYLOAD = dict(total_funding=1500000, funding_rounds=2, company_age=3,
               milestones=4, relationships=8, distinct_people=6,
               funding_amount_coverage=1.0, prediction_date='2010-06-15')

class PredictionApiTests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        register_prediction_routes(app)
        self.client = app.test_client()

    def test_models(self):
        self.assertEqual(self.client.get('/api/models').json['default'], 'local_weighted_lr')

    def test_validation(self):
        r = self.client.post('/api/validate-input', json=PAYLOAD)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json['features']['funding_velocity'], 500000)

    def test_invalid_input(self):
        for payload in ({}, [], dict(PAYLOAD, funding_rounds=-1), dict(PAYLOAD, extra=1)):
            self.assertEqual(self.client.post('/api/validate-input', json=payload).status_code, 400)

    def test_non_json(self):
        self.assertEqual(self.client.post('/api/predict', data='bad').status_code, 415)

    def test_invalid_live_flag(self):
        self.assertEqual(self.client.post('/api/predict', json=dict(PAYLOAD, use_llm='false')).status_code, 400)

    @patch('stigmergic_xrag.prediction.engine.PredictionEngine')
    def test_offline_default(self, factory):
        factory.return_value.predict.return_value = {'prediction_source':'local_weighted_lr','api_requests':0}
        r = self.client.post('/api/predict', json=PAYLOAD)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json['api_requests'], 0)
        self.assertFalse(factory.return_value.predict.call_args.kwargs['use_llm'])

    @patch('stigmergic_xrag.prediction.engine.PredictionEngine')
    def test_live_opt_in_and_fallback(self, factory):
        factory.return_value.predict.return_value = {'prediction_source':'local_weighted_lr','llm_error':'Gemini request failed (503)','api_requests':1}
        r = self.client.post('/api/predict', json=dict(PAYLOAD,use_llm=True))
        self.assertEqual(r.status_code, 200)
        self.assertTrue(factory.return_value.predict.call_args.kwargs['use_llm'])
        self.assertEqual(r.json['prediction_source'], 'local_weighted_lr')

    @patch('stigmergic_xrag.prediction.engine.PredictionEngine')
    def test_health(self, factory):
        factory.return_value.artifacts.summary.return_value = {'historical_companies':630}
        factory.return_value.llm.api_key = 'fake-secret'
        r = self.client.get('/api/prediction-health')
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json['gemini_key_configured'])
        self.assertNotIn('fake-secret', r.get_data(as_text=True))

    @patch('stigmergic_xrag.prediction.engine.PredictionEngine', side_effect=FileNotFoundError('private path'))
    def test_unavailable(self, factory):
        r = self.client.get('/api/prediction-health')
        self.assertEqual(r.status_code, 503)
        self.assertNotIn('private path', r.get_data(as_text=True))

if __name__ == '__main__':
    unittest.main(verbosity=2)
