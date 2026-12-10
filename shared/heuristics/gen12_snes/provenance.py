"""Strict compatibility for states created before the package relocation.

Only the known legacy source manifest may cross the packaging change. Every
algorithm/data/seed/config check in PersistentSNES.restore remains enforced.
Historical state files are never rewritten.
"""
import json
from pathlib import Path

from .engine.io import digest
from .engine.snes import PersistentSNES


def restore_optimizer(path, context, config):
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        saved = json.loads(str(archive['metadata_json']))['context']
    if saved == context:
        return PersistentSNES.restore(path, context, config)
    legacy = json.loads(Path(__file__).with_name('migration.json').read_text())['engine_source_sha256']
    if saved.get('source_sha256') != legacy:
        raise ValueError('Unknown state source identity; refusing migration')
    # These are the only files changed/removed by the packaging migration.
    packaging = {'run.py', 'test_minimal.py'}
    engine = Path(__file__).with_name('engine')
    actual = {p.name: digest(p) for p in engine.glob('*.py')}
    if actual != context.get('source_sha256'):
        raise ValueError('Current source identity mismatch')
    if {k: v for k, v in actual.items() if k not in packaging} != {
            k: v for k, v in legacy.items() if k not in packaging}:
        raise ValueError('Algorithm source changed; legacy state cannot be migrated')
    if {k: v for k, v in saved.items() if k != 'source_sha256'} != {
            k: v for k, v in context.items() if k != 'source_sha256'}:
        raise ValueError('State checkpoint/selection/data/seed/dimension mismatch')
    # Validate the unchanged original file with its authenticated original context.
    # The caller saves any future state with the current context.
    return PersistentSNES.restore(path, saved, config)
