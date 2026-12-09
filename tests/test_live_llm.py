import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from stigmergic_xrag.prediction.serialization import company_evidence
from stigmergic_xrag.prediction.validation import validate_response, ResponseValidationError
from stigmergic_xrag.prediction.cache import PredictionCache
from stigmergic_xrag.prediction.llm_client import GeminiClient, LLMUnavailable

GOOD = {'prediction': 'SUCCESS', 'explanation': 'E01 is relevant.',
        'cited_evidence': ['E01'], 'limitations': 'Historical data only.'}

class TestLiveLLM(unittest.TestCase):
    def test_valid_response(self):
        self.assertEqual(validate_response(json.dumps(GOOD), ['E01']), GOOD)

    def test_unknown_id(self):
        with self.assertRaises(ResponseValidationError):
            validate_response(json.dumps({**GOOD, 'cited_evidence': ['E99']}), ['E01'])

    def test_unknown_text_id(self):
        with self.assertRaises(ResponseValidationError):
            validate_response(json.dumps({**GOOD, 'explanation': 'E99 is relevant.'}), ['E01'])

    def test_bad_json(self):
        with self.assertRaises(ResponseValidationError):
            validate_response('not JSON', ['E01'])

    def test_duplicate_id(self):
        with self.assertRaises(ResponseValidationError):
            validate_response(json.dumps({**GOOD, 'cited_evidence': ['E01', 'E01']}), ['E01'])

    def test_missing_feature_serialization(self):
        row = dict(total_funding=None, funding_rounds=2, company_age=3.123456,
                   funding_velocity=None, milestones=0, milestone_velocity=0,
                   relationships=8, relationship_density=2.123456, funding_amount_coverage=0)
        result = company_evidence(row)
        self.assertIsNone(result['Documented funding (USD)'])
        self.assertIs(type(result['Recorded funding rounds']), int)
        self.assertEqual(result['Company age (years)'], 3.1235)

    @patch.dict('os.environ', {'LLM_MODEL': 'gemini-3.5-flash-lite', 'LLM_TEMPERATURE': '0',
        'LLM_MAX_TOKENS': '2048', 'LLM_BASE_URL': 'https://generativelanguage.googleapis.com/v1beta/openai/'})
    def test_cache_and_no_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            mock = Mock()
            mock.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=json.dumps(GOOD)))],
                usage=None, model='gemini-3.5-flash-lite')
            client = GeminiClient(PredictionCache(tmp), client=mock)
            messages = [{'role': 'user', 'content': 'test'}]
            first = client.predict(messages, ['E01'])
            second = client.predict(messages, ['E01'])
            self.assertEqual(first['api_requests'], 1)
            self.assertEqual(second['api_requests'], 0)
            self.assertEqual(second['source'], 'cache')
            mock.chat.completions.create.assert_called_once()
            self.assertNotIn('response_format', mock.chat.completions.create.call_args.kwargs)

    @patch.dict('os.environ', {'LLM_MODEL': 'gemini-3.5-flash-lite', 'LLM_TEMPERATURE': '0',
        'LLM_MAX_TOKENS': '2048', 'LLM_BASE_URL': 'https://generativelanguage.googleapis.com/v1beta/openai/'})
    def test_truncation_not_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            mock = Mock()
            mock.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(finish_reason='length', message=SimpleNamespace(content=json.dumps(GOOD)))])
            client = GeminiClient(PredictionCache(tmp), client=mock)
            with self.assertRaises(LLMUnavailable):
                client.predict([{'role': 'user', 'content': 'test'}], ['E01'])
            self.assertEqual(list(Path(tmp).iterdir()), [])

if __name__ == '__main__':
    unittest.main(verbosity=2)
