import json
import re


class ResponseValidationError(ValueError):
    pass


def validate_response(content, allowed_ids):
    if not isinstance(content, str) or not content.strip():
        raise ResponseValidationError('Empty model response')
    try:
        result = json.loads(content)
    except ValueError as exc:
        raise ResponseValidationError('Model did not return valid JSON') from exc
    required = {'prediction', 'explanation', 'cited_evidence', 'limitations'}
    if not isinstance(result, dict) or set(result) != required:
        raise ResponseValidationError('Unexpected response schema')
    if result['prediction'] not in ('SUCCESS', 'FAILURE'):
        raise ResponseValidationError('Invalid prediction label')
    for field in ('explanation', 'limitations'):
        if not isinstance(result[field], str) or not result[field].strip():
            raise ResponseValidationError(f'Invalid {field}')
    citations = result['cited_evidence']
    allowed = set(allowed_ids)
    if not isinstance(citations, list) or any(not isinstance(c, str) or c not in allowed for c in citations):
        raise ResponseValidationError('Unknown or malformed citation ID')
    if len(citations) != len(set(citations)):
        raise ResponseValidationError('Duplicate citation ID')
    mentioned = set(re.findall(r'\bE\d+\b', result['explanation'] + ' ' + result['limitations']))
    if not mentioned <= allowed:
        raise ResponseValidationError('Unknown evidence ID in response text')
    # This check verifies ID existence, not semantic support of claims.
    return result
