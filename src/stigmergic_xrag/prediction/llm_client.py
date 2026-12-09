import os
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from .validation import validate_response, ResponseValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class LLMUnavailable(RuntimeError):
    def __init__(self, message, requests=0):
        super().__init__(message)
        self.requests = requests


class GeminiClient:
    def __init__(self, cache, client=None):
        load_dotenv(PROJECT_ROOT / '.env')
        self.cache = cache
        self.model = os.getenv('LLM_MODEL', 'gemini-3.5-flash-lite')
        self.base_url = os.getenv('LLM_BASE_URL', 'https://generativelanguage.googleapis.com/v1beta/openai/')
        self.temperature = float(os.getenv('LLM_TEMPERATURE', '0'))
        self.max_tokens = int(os.getenv('LLM_MAX_TOKENS', '2048'))
        self.timeout = float(os.getenv('LLM_TIMEOUT', '60'))
        self.api_key = os.getenv('GEMINI_API_KEY')
        self.client = client
        if (self.model != 'gemini-3.5-flash-lite' or self.temperature != 0 or self.max_tokens != 2048):
            raise ValueError('LLM configuration differs from frozen research settings')
        if self.base_url.rstrip('/') != 'https://generativelanguage.googleapis.com/v1beta/openai':
            raise ValueError('Unexpected Gemini endpoint')

    def predict(self, messages, allowed_ids):
        request = {'version': 1, 'endpoint': self.base_url, 'model': self.model,
                   'temperature': self.temperature, 'max_tokens': self.max_tokens,
                   'messages': messages}
        key = self.cache.key(request)
        cached = self.cache.get(key)
        if cached is not None:
            try:
                prediction = validate_response(cached['response'], allowed_ids)
                return {'prediction': prediction, 'source': 'cache', 'api_requests': 0,
                        'model': self.model, 'cache_key': key, 'usage': None}
            except ResponseValidationError:
                pass
        if self.client is None:
            if not self.api_key:
                raise LLMUnavailable('Gemini API key not configured')
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url,
                                 timeout=self.timeout, max_retries=0)
        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(model=self.model, messages=messages,
                temperature=self.temperature, max_tokens=self.max_tokens)
            choice = response.choices[0]
            if choice.finish_reason != 'stop':
                raise ResponseValidationError('Incomplete model response')
            parsed = validate_response(choice.message.content, allowed_ids)
        except OpenAIError as exc:
            # Avoid returning provider payloads or credentials to the browser.
            status = getattr(exc, 'status_code', None)
            raise LLMUnavailable(f'Gemini request failed ({status or type(exc).__name__})', 1) from exc
        except (ResponseValidationError, IndexError, AttributeError) as exc:
            raise LLMUnavailable('Gemini response failed validation', 1) from exc
        usage = getattr(response, 'usage', None)
        tokens = None if usage is None else {'input_tokens': usage.prompt_tokens,
                    'output_tokens': usage.completion_tokens, 'total_tokens': usage.total_tokens}
        warning = None
        try:
            self.cache.put(key, {'response': choice.message.content, 'model': response.model})
        except OSError:
            warning = 'Response could not be cached'
        return {'prediction': parsed, 'source': 'live', 'api_requests': 1,
                'model': response.model, 'cache_key': key, 'usage': tokens,
                'runtime_seconds': time.perf_counter() - started, 'cache_warning': warning}
