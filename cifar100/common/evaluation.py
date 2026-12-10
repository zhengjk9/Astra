"""Batch evaluation: only aggregate feedback leaves the trusted evaluator."""
import math
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import collate
from .artifacts import write_json, read_json, sha256


def device_for(value='auto'):
    if value == 'auto':
        value = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device = torch.device(value)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable')
    return device


@torch.no_grad()
def measure(model, dataset, *, device='auto', batch_size=32, before_forward=None):
    if type(batch_size) is not int or batch_size < 1 or not len(dataset):
        raise ValueError('Positive batch size and nonempty dataset required')
    device = device_for(device)
    previous_device = next(model.parameters()).device
    previous_mode = model.training
    model.to(device).eval()
    predictions, labels, loss = [], [], 0.0
    try:
        for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate):
            if before_forward:
                before_forward(len(batch['labels']))
            logits = model(pixel_values=batch['pixel_values'].to(device)).logits.float()
            y = batch['labels'].to(device)
            if logits.shape != (len(y), 100) or not torch.isfinite(logits).all():
                raise ValueError('Invalid logits')
            loss += float(torch.nn.functional.cross_entropy(logits, y, reduction='sum'))
            predictions.append(logits.argmax(-1).cpu().numpy()); labels.append(y.cpu().numpy())
    finally:
        model.to(previous_device).train(previous_mode)
    pred, y = np.concatenate(predictions), np.concatenate(labels)
    confusion = np.bincount(100*y + pred, minlength=10000).reshape(100,100)
    return {'accuracy': float((pred == y).mean()), 'cross_entropy': loss / len(y),
            'count': len(y), 'confusion_matrix': confusion.tolist()}, pred, y


class ValidationEvaluator:
    def __init__(self, model, dataset, *, device='auto', batch_size=32, max_calls=None, before_forward=None, log_path=None):
        self.dataset, self.device, self.batch_size = dataset, device, batch_size
        self.max_calls, self.calls, self.before_forward, self.log_path = max_calls, 0, before_forward, log_path
        self.baseline, pred, y = measure(model, dataset, device=device, batch_size=batch_size, before_forward=before_forward)
        self.base_correct = pred == y

    def evaluate(self, model):
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise ValueError('Validation query budget exhausted')
        self.calls += 1
        metrics, pred, y = measure(model, self.dataset, device=self.device, batch_size=self.batch_size, before_forward=self.before_forward)
        correct = pred == y
        fixed = int(np.count_nonzero(~self.base_correct & correct)); broken = int(np.count_nonzero(self.base_correct & ~correct))
        result = {k: metrics[k] for k in ('accuracy','cross_entropy','count')}
        result.update(fixed=fixed, broken=broken, score=fixed-broken)
        if self.log_path:
            from mnist.weightcode_astra.upstream.weightcode.harness.jsonio import append_jsonl
            append_jsonl(self.log_path, {'query': self.calls, **result})
        return result


def evaluate_run(run, *, device='auto', batch_size=32, before_forward=None):
    from pathlib import Path
    from .model import load_checkpoint
    from .data import DataStore
    root = Path(run).resolve()
    state = read_json(root / 'state.json')
    if state['status'] != 'completed':
        raise ValueError('Final evaluation requires a completed, frozen run')
    config = read_json(root / 'run.json')
    data = DataStore(config['data_root'])
    if data.identity != config['data_identity']:
        raise ValueError('Run data identity mismatch')
    frozen = read_json(root / 'frozen.json')
    for name in ('model','starting_model'):
        if sha256(root / name / 'checkpoint.json') != frozen[name]:
            raise ValueError('Frozen checkpoint identity mismatch')
    final, processor = load_checkpoint(root / 'model')
    base, base_processor = load_checkpoint(root / 'starting_model')
    result = {'splits': {}}
    for split in ('validation','test'):
        ds = data.dataset(split, processor)
        bm, bp, y = measure(base, ds, device=device, batch_size=batch_size, before_forward=before_forward)
        fm, fp, _ = measure(final, ds, device=device, batch_size=batch_size, before_forward=before_forward)
        fm.update(fixed=int(np.count_nonzero((bp != y) & (fp == y))), broken=int(np.count_nonzero((bp == y) & (fp != y))))
        result['splits'][split] = {'base': bm, 'final': fm}
    write_json(root / 'evaluation.json', result)
    return result
