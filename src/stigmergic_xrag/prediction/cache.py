import hashlib
import json
import os
import tempfile
from pathlib import Path


class PredictionCache:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(request):
        return hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False,
                                        allow_nan=False).encode('utf-8')).hexdigest()

    def get(self, key):
        try:
            record = json.loads((self.directory / f'{key}.json').read_text(encoding='utf-8'))
            if record.get('cache_key') == key and isinstance(record.get('response'), str):
                return record
        except (FileNotFoundError, ValueError, OSError, AttributeError):
            pass
        return None

    def put(self, key, record):
        fd, name = tempfile.mkstemp(dir=self.directory, suffix='.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump({'cache_key': key, **record}, f, ensure_ascii=False, allow_nan=False)
            os.replace(name, self.directory / f'{key}.json')
        finally:
            if os.path.exists(name):
                os.unlink(name)
