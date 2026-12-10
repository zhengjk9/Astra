"""Named CIFAR-100 repair checkpoints, pinned by their checkpoint manifests."""
from pathlib import Path

from .artifacts import read_json, sha256


CIFAR100_ROOT = Path(__file__).resolve().parents[1]
REGISTERED_STARTS = {
    'vit_ridge': {
        'checkpoint': 'experiments/ridge_pretrained_rerun_20261210/checkpoint',
        'checkpoint_sha256': '89fcef6e06c831af41c26055bc118c4c3f13addea15c92e7f11402d4848a0730',
        'accuracy': {'train': 0.848225, 'validation': 0.8352, 'test': 0.8358},
    },
    'vit_finetune_1epoch': {
        'checkpoint': 'experiments/starting_points_20261210_110732/training/last',
        'checkpoint_sha256': 'f37a5bd46451a4b9083539843b558b97bcd5e97bb9cb3efcb30e705b6103f174',
        'accuracy': {'train': 0.82815, 'validation': 0.8197, 'test': 0.8184},
    },
}


def resolve_registered_start(name, *, data_identity):
    """Resolve the pinned checkpoint for a matching data split."""
    if name not in REGISTERED_STARTS:
        raise ValueError(f'Unknown starting point {name!r}; choose from {", ".join(REGISTERED_STARTS)}')
    entry = REGISTERED_STARTS[name]
    checkpoint = CIFAR100_ROOT / entry['checkpoint']
    manifest = checkpoint / 'checkpoint.json'
    if not manifest.is_file():
        raise FileNotFoundError(f'Registered starting point {name} requires {manifest}')
    digest = sha256(manifest)
    if digest != entry['checkpoint_sha256']:
        raise ValueError(f'Registered starting point {name}: checkpoint manifest hash mismatch')
    if read_json(manifest)['metadata'].get('data_identity') != data_identity:
        raise ValueError(f'Registered starting point {name}: data split identity mismatch')
    return checkpoint, digest
