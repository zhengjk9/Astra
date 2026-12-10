"""Pluggable diagnostic collection, immutable task inputs and checkpoint binding."""
from pathlib import Path
import numpy as np
from .artifacts import new_directory, read_json, write_json, sha256
from .data import DataStore
from .model import load_checkpoint, save_checkpoint
from .evaluation import measure


def prepare_diagnostic(data_root, output, *, ids=None, selector=None, metadata=None):
    if (ids is None) == (selector is None):
        raise ValueError('Provide either explicit IDs or a selector callback')
    data = DataStore(data_root)
    # The selector owns its policy; no worst-class rule is imposed here.
    selected = selector(data) if selector is not None else ids
    selected = data.validate_diagnostic_ids(selected)
    root = new_directory(output)
    np.save(root / 'ids.npy', selected, allow_pickle=False)
    write_json(root / 'diagnostic.json', {'format': 'cifar100.diagnostic.v1', 'data_identity': data.identity,
        'ids_sha256': sha256(root / 'ids.npy'), 'count': len(selected), 'metadata': metadata or {}})
    return root


def prepare_task(data_root, checkpoint, diagnostic, output, *, starting_point=None, device='auto', batch_size=32):
    if (checkpoint is None) == (starting_point is None):
        raise ValueError('Provide either a checkpoint path or a registered starting point')
    data = DataStore(data_root)
    provenance = {}
    if starting_point is not None:
        from .start_catalog import resolve_registered_start
        checkpoint, digest = resolve_registered_start(starting_point, data_identity=data.identity)
        provenance = {'starting_point': starting_point, 'source_checkpoint_sha256': digest}
    diagnostic = Path(diagnostic).resolve()
    spec = read_json(diagnostic / 'diagnostic.json')
    if spec['format'] != 'cifar100.diagnostic.v1' or spec['data_identity'] != data.identity or sha256(diagnostic / 'ids.npy') != spec['ids_sha256']:
        raise ValueError('Diagnostic identity mismatch')
    ids = data.validate_diagnostic_ids(np.load(diagnostic / 'ids.npy', allow_pickle=False))
    model, processor = load_checkpoint(checkpoint)
    dataset = data.dataset('train', processor, ids=ids)
    metrics, pred, y = measure(model, dataset, device=device, batch_size=batch_size)
    root = new_directory(output)
    save_checkpoint(model, processor, root / 'model',
                    metadata={'source': str(Path(checkpoint).resolve()), **provenance})
    np.savez(root / 'diagnostic.npz', ids=ids, predictions=pred, positive=(pred == y), y=y)
    write_json(root / 'task.json', {'format': 'cifar100.repair-task.v1', 'data_root': str(data.root),
        'data_identity': data.identity, 'checkpoint_sha256': sha256(root / 'model/checkpoint.json'),
        'diagnostic_sha256': sha256(root / 'diagnostic.npz'), 'source_diagnostic': str(diagnostic),
        'metrics': metrics, 'positive_count': int((pred == y).sum()), 'negative_count': int((pred != y).sum()),
        **provenance})
    return root


class RepairTask:
    def __init__(self, path, *, data_root=None):
        self.root = Path(path).resolve()
        self.spec = read_json(self.root / 'task.json')
        self.data = DataStore(data_root or self.spec['data_root'])
        if self.spec['format'] != 'cifar100.repair-task.v1' or self.spec['data_identity'] != self.data.identity:
            raise ValueError('Repair task data identity mismatch')
        for file, key in [('model/checkpoint.json','checkpoint_sha256'), ('diagnostic.npz','diagnostic_sha256')]:
            if sha256(self.root / file) != self.spec[key]:
                raise ValueError('Repair task artifact mismatch')
        with np.load(self.root / 'diagnostic.npz', allow_pickle=False) as arrays:
            self.diagnostic = dict(arrays)
        self.data.validate_diagnostic_ids(self.diagnostic['ids'])

    def starting_model(self, checkpoint=None):
        model, processor = load_checkpoint(checkpoint or self.root / 'model')
        if checkpoint is not None:
            original = read_json(self.root / 'model/config.json')
            fields = ('image_size', 'patch_size', 'num_channels', 'hidden_size',
                      'num_hidden_layers', 'num_attention_heads', 'intermediate_size',
                      'hidden_act', 'layer_norm_eps', 'qkv_bias', 'id2label')
            current = read_json(Path(checkpoint) / 'config.json')
            if any(original.get(k) != current.get(k) for k in fields):
                raise ValueError('External checkpoint must match the task architecture and label mapping')
            expected = read_json(self.root / 'model/preprocessor_config.json')
            actual = read_json(Path(checkpoint) / 'preprocessor_config.json')
            if expected != actual:
                raise ValueError('External checkpoint preprocessing differs from the task')
        return model, processor

    def diagnostic_dataset(self, processor):
        return self.data.dataset('train', processor, ids=self.diagnostic['ids'])
