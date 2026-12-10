"""Small, explicit artifact lifecycle; all CLI paths are relative to the cwd."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def new_directory(path):
    path = Path(path).expanduser().resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f'Output must be a new or empty directory: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def run_directory(path, config):
    root = new_directory(path)
    write_json(root / 'run.json', config)
    write_json(root / 'state.json', {'status': 'running'})
    try:
        yield root
    except BaseException as error:
        write_json(root / 'state.json', {'status': 'failed', 'error': f'{type(error).__name__}: {error}'})
        raise
    else:
        write_json(root / 'state.json', {'status': 'completed'})
