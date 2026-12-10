from pathlib import Path
import numpy as np
import pytest
import torch

@pytest.fixture(autouse=True)
def small_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny_model():
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
    torch.manual_seed(3)
    config = ViTConfig(image_size=16, patch_size=8, hidden_size=24, intermediate_size=36,
                       num_hidden_layers=2, num_attention_heads=3, num_labels=100)
    config._attn_implementation = 'eager'
    model = ViTForImageClassification(config).eval()
    processor = ViTImageProcessor(size={'height':16, 'width':16}, image_mean=[.5]*3, image_std=[.5]*3)
    return model, processor


@pytest.fixture
def data_root(tmp_path):
    from cifar100.common.data import prepare_arrays
    rng = np.random.default_rng(4)
    return prepare_arrays(tmp_path / 'data', rng.integers(0,256,(8,32,32,3),dtype=np.uint8),
        np.repeat([0,1],4), rng.integers(0,256,(4,32,32,3),dtype=np.uint8), np.repeat([0,1],2),
        validation_per_class=1, fixture=True)


@pytest.fixture
def task(tmp_path, data_root, tiny_model):
    from cifar100.common.data import DataStore
    from cifar100.common.model import save_checkpoint
    from cifar100.common.tasks import prepare_diagnostic, prepare_task, RepairTask
    model, processor = tiny_model
    with torch.no_grad():
        model.classifier.weight.zero_(); model.classifier.bias.zero_(); model.classifier.bias[0] = 1
    ckpt = save_checkpoint(model, processor, tmp_path / 'checkpoint')
    diagnostic = prepare_diagnostic(data_root, tmp_path / 'diagnostic', ids=DataStore(data_root).ids('train'))
    path = prepare_task(data_root, ckpt, diagnostic, tmp_path / 'task', device='cpu', batch_size=2)
    return RepairTask(path)
