"""The only model in Gen9: 784 -> 100 ReLU -> 100 ReLU -> 10 logits."""
from pathlib import Path
import hashlib
import numpy as np

SHAPES = {'W1': (784,100), 'b1': (100,), 'W2': (100,100),
          'b2': (100,), 'W3': (100,10), 'b3': (10,)}

def load_model(path):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(SHAPES):
            raise ValueError('Expected exactly six canonical weight arrays')
        model = {k: np.array(z[k], dtype=np.float32, order='C') for k in SHAPES}
    for k, shape in SHAPES.items():
        if model[k].shape != shape or not np.isfinite(model[k]).all():
            raise ValueError(f'Invalid {k}')
    return model

def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **model)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def forward(model, x):
    z1 = x @ model['W1'] + model['b1']
    h1 = np.maximum(z1, 0)
    z2 = h1 @ model['W2'] + model['b2']
    h2 = np.maximum(z2, 0)
    logits = h2 @ model['W3'] + model['b3']
    return z1, h1, z2, h2, logits

def score(logits, y, objective='ce', ce_weight=.05):
    shifted = logits - logits.max(1, keepdims=True)
    ce = float((np.log(np.exp(shifted).sum(1)) - shifted[np.arange(len(y)), y]).mean(dtype=np.float64))
    error = float(np.mean(logits.argmax(1) != y))
    if objective == 'ce':
        return ce
    if objective == 'error_ce':
        return error + ce_weight * ce
    raise ValueError('Unknown objective')

def metrics(model, x, y, original=None):
    logits = forward(model, x)[-1]
    correct = logits.argmax(1) == y
    result = dict(n=len(y), correct=int(correct.sum()), accuracy=float(correct.mean()),
                  ce=score(logits,y))
    if original is not None:
        before = forward(original, x)[-1].argmax(1) == y
        result.update(before=float(before.mean()), fixed=int((~before & correct).sum()),
                      broken=int((before & ~correct).sum()))
    return result

