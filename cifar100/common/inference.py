"""Standalone NumPy ViT evaluator exported verbatim to the isolated sandbox.

Matches eager Hugging Face ViT in eval mode; no autograd, imports from the repo,
checkpoint loading, data access or GPU access is available to generated code.
"""
import math
import numpy as np


def module_names(config):
    names = ['vit.embeddings.patch_embeddings.projection', 'vit.embeddings.patch_embeddings',
             'vit.embeddings.dropout', 'vit.embeddings']
    for i in range(config['num_hidden_layers']):
        prefix = f'vit.encoder.layer.{i}'
        names += [prefix + '.' + suffix for suffix in (
            'layernorm_before', 'attention.attention.query', 'attention.attention.key',
            'attention.attention.value', 'attention.attention.probabilities', 'attention.attention.dropout',
            'attention.attention', 'attention.output.dense', 'attention.output.dropout', 'attention.output',
            'attention', 'residual_attention', 'layernorm_after', 'intermediate.dense', 'intermediate',
            'output.dense', 'output.dropout', 'output', '')]
        names[-1] = prefix
    return names + ['vit.encoder', 'vit.layernorm', 'vit', 'classifier']


def vit_forward(params, x, config, modules=None):
    x = np.asarray(x, dtype=np.float32)
    size, patch = config['image_size'], config['patch_size']
    if x.ndim != 4 or x.shape[1:] != (3, size, size) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite, preprocessed float32 [N,3,image_size,image_size]')
    names = module_names(config)
    if modules is None:
        modules = ['vit.embeddings'] + [f'vit.encoder.layer.{i}' for i in range(config['num_hidden_layers'])] + ['vit.layernorm']
    if isinstance(modules, str):
        if modules != 'all':
            raise ValueError('modules must be a list of names or "all"')
        modules = names
    if not isinstance(modules, (tuple, list)) or set(modules) - set(names):
        raise ValueError('Unknown ViT module requested')
    selected, outputs = set(modules), {}
    def record(name, value):
        if name in selected:
            outputs[name] = value.copy()
        return value
    def linear(value, name):
        return record(name, value @ params[name + '.weight'].T + params[name + '.bias'])
    def norm(value, name):
        mean = value.mean(axis=-1, keepdims=True)
        variance = ((value - mean) ** 2).mean(axis=-1, keepdims=True)
        return record(name, (value - mean) / np.sqrt(variance + np.float32(config['layer_norm_eps'])) * params[name + '.weight'] + params[name + '.bias'])
    n, h, heads = len(x), config['hidden_size'], config['num_attention_heads']
    grid = size // patch
    patches = x.reshape(n, 3, grid, patch, grid, patch).transpose(0, 2, 4, 1, 3, 5).reshape(n, grid * grid, -1)
    name = 'vit.embeddings.patch_embeddings.projection'
    tokens = patches @ params[name + '.weight'].reshape(h, -1).T + params[name + '.bias']
    record(name, tokens.transpose(0, 2, 1).reshape(n, h, grid, grid))
    record('vit.embeddings.patch_embeddings', tokens)
    cls = np.broadcast_to(params['vit.embeddings.cls_token'], (n, 1, h))
    tokens = np.concatenate([cls, tokens], axis=1) + params['vit.embeddings.position_embeddings']
    record('vit.embeddings.dropout', tokens); record('vit.embeddings', tokens)
    erf = np.frompyfunc(math.erf, 1, 1)
    for i in range(config['num_hidden_layers']):
        prefix = f'vit.encoder.layer.{i}'
        value = norm(tokens, prefix + '.layernorm_before')
        q, k, v = [linear(value, prefix + '.attention.attention.' + part).reshape(n, -1, heads, h // heads).transpose(0, 2, 1, 3)
                   for part in ('query', 'key', 'value')]
        scores = (q @ k.swapaxes(-1, -2)) / np.float32(math.sqrt(h // heads))
        scores -= scores.max(axis=-1, keepdims=True)
        probabilities = np.exp(scores); probabilities /= probabilities.sum(axis=-1, keepdims=True)
        record(prefix + '.attention.attention.probabilities', probabilities)
        record(prefix + '.attention.attention.dropout', probabilities)
        context = (probabilities @ v).transpose(0, 2, 1, 3).reshape(n, -1, h)
        record(prefix + '.attention.attention', context)
        value = linear(context, prefix + '.attention.output.dense')
        for suffix in ('attention.output.dropout', 'attention.output', 'attention'):
            record(prefix + '.' + suffix, value)
        residual = tokens + value
        record(prefix + '.residual_attention', residual)
        value = norm(residual, prefix + '.layernorm_after')
        value = linear(value, prefix + '.intermediate.dense')
        value = np.float32(0.5) * value * (np.float32(1) + erf(value.astype(np.float64) / math.sqrt(2)).astype(np.float32))
        record(prefix + '.intermediate', value)
        value = linear(value, prefix + '.output.dense')
        record(prefix + '.output.dropout', value)
        tokens = value + residual
        record(prefix + '.output', tokens); record(prefix, tokens)
    record('vit.encoder', tokens)
    tokens = norm(tokens, 'vit.layernorm'); record('vit', tokens)
    logits = linear(tokens[:, 0], 'classifier')
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite ViT logits')
    return {'logits': logits, 'activations': outputs}


def sandbox_source(config, batch_size, *, counted=True):
    """Export only the evaluator plus protocol guards; never serialize host code."""
    import inspect
    import json
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('forward batch size must be positive')
    source = 'import math\nimport numpy as np\nimport builtins\n'
    source += inspect.getsource(module_names) + '\n' + inspect.getsource(vit_forward)
    source += '\nCONFIG = ' + repr(json.loads(json.dumps(config))) + '\n'
    source += 'BATCH_SIZE = ' + str(batch_size) + '\nCOUNTED = ' + repr(counted) + '\n'
    source += '''
def iter_forward_activations(params, x, modules=None):
    x = np.asarray(x, dtype=np.float32)
    guard = getattr(builtins, '_weightcode_validate_forward', None)
    if guard is not None:
        guard(params, x)
    if not len(x):
        raise ValueError('Empty forward input')
    for start in range(0, len(x), BATCH_SIZE):
        if start and guard is not None:
            guard(params, x)
        batch = x[start:start+BATCH_SIZE]
        if COUNTED:
            builtins._weightcode_charge_forward(len(batch))
        yield {'start': start, 'stop': start + len(batch), **vit_forward(params, batch, CONFIG, modules)}

def forward_activations(params, x, modules=None):
    chunks = list(iter_forward_activations(params, x, modules=modules))
    return {'logits': np.concatenate([c['logits'] for c in chunks]),
            'activations': {k: np.concatenate([c['activations'][k] for c in chunks])
                            for k in chunks[0]['activations']}}

def forward(params, x):
    return forward_activations(params, x, modules=[])['logits']
'''
    return source
