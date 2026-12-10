"""Local-only Hugging Face ViT checkpoints, with explicit artifact seals."""
from pathlib import Path
import torch
from .artifacts import new_directory, read_json, write_json, sha256

DEFAULT_PRETRAINED = '/home/szj/data/hf_models/vit-base-patch16-224-in21k'


def validate_model(model):
    from transformers import ViTForImageClassification
    if not isinstance(model, ViTForImageClassification) or model.config.num_labels != 100:
        raise ValueError('Expected ViTForImageClassification with 100 fine labels')
    if not hasattr(model.vit, 'encoder'):
        raise ValueError('Unsupported ViT parameter schema; use the pinned transformers==4.57.1 environment')
    c = model.config
    if c.hidden_act != 'gelu' or not c.qkv_bias or c.num_channels != 3 or c.image_size % c.patch_size:
        raise ValueError('Supported ViT requires GELU, biased QKV, RGB and divisible square patches')
    if any(p.dtype != torch.float32 or not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Repair checkpoints must contain finite float32 parameters')


def load_pretrained(path=DEFAULT_PRETRAINED, *, classes=None, seed=0):
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
    path = Path(path).expanduser().resolve()
    config = ViTConfig.from_pretrained(path, local_files_only=True)
    config.num_labels = 100
    if classes:
        config.id2label = dict(enumerate(classes)); config.label2id = {v: k for k, v in enumerate(classes)}
    # Only the new classifier is initialized. Loading failures remain explicit.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model, info = ViTForImageClassification.from_pretrained(path, config=config,
            local_files_only=True, output_loading_info=True, attn_implementation='eager')
    missing = set(info.get('missing_keys', []))
    if missing - {'classifier.weight', 'classifier.bias'}:
        raise ValueError(f'Pretrained backbone has missing weights: {sorted(missing)}')
    validate_model(model)
    return model.eval(), ViTImageProcessor.from_pretrained(path, local_files_only=True)


def save_checkpoint(model, processor, output, *, metadata=None, replace=False):
    validate_model(model)
    root = Path(output).resolve() if replace else new_directory(output)
    root.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(root, safe_serialization=True)
    processor.save_pretrained(root)
    names = ['config.json', 'preprocessor_config.json', 'model.safetensors']
    write_json(root / 'checkpoint.json', {'format': 'cifar100.vit.v1', 'metadata': metadata or {},
                                         'files': {n: sha256(root / n) for n in names}})
    return root


def load_checkpoint(path):
    from transformers import ViTForImageClassification, ViTImageProcessor
    root = Path(path).expanduser().resolve()
    seal = read_json(root / 'checkpoint.json')
    if seal['format'] != 'cifar100.vit.v1':
        raise ValueError('Expected a CIFAR-100 repair checkpoint')
    for name, digest in seal['files'].items():
        if Path(name).name != name or sha256(root / name) != digest:
            raise ValueError(f'Checkpoint integrity mismatch: {name}')
    model = ViTForImageClassification.from_pretrained(root, local_files_only=True, attn_implementation='eager')
    validate_model(model)
    return model.eval(), ViTImageProcessor.from_pretrained(root, local_files_only=True)


def params_numpy(model):
    return {name: p.detach().cpu().numpy().copy() for name, p in model.named_parameters()}


def assign_params(model, params):
    named = dict(model.named_parameters())
    if set(named) != set(params):
        raise ValueError('Parameter names differ from the fixed architecture')
    with torch.no_grad():
        for name, p in named.items():
            value = torch.as_tensor(params[name])
            if value.shape != p.shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f'Invalid parameter: {name}')
            p.copy_(value)
    return model.eval()
