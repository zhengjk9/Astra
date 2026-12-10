"""Explicit local CIFAR-100 import and reproducible, disjoint stratified IDs."""
import io
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from .artifacts import new_directory, read_json, write_json, sha256

FORMAT = 'cifar100.stratified.v1'


def prepare_arrays(output, train_images, train_labels, test_images, test_labels, *,
                   validation_per_class=100, seed=0, classes=None, fixture=False, source=None):
    arrays = [np.asarray(v) for v in (train_images, train_labels, test_images, test_labels)]
    x, y, tx, ty = arrays
    if type(seed) is not int or seed < 0 or type(validation_per_class) is not int or validation_per_class < 1:
        raise ValueError('seed must be nonnegative; validation_per_class must be positive')
    for images, labels in ((x, y), (tx, ty)):
        if images.dtype != np.uint8 or images.shape != (len(labels), 32, 32, 3):
            raise ValueError('Expected uint8 [N,32,32,3] images')
        if labels.ndim != 1 or labels.dtype.kind not in 'iu' or np.any((labels < 0) | (labels >= 100)):
            raise ValueError('Expected fine labels in [0,100)')
    if not fixture and (len(x) != 50000 or len(tx) != 10000 or
                        not np.all(np.bincount(y, minlength=100) == 500) or
                        not np.all(np.bincount(ty, minlength=100) == 100) or validation_per_class != 100):
        raise ValueError('Production protocol requires official 50k/10k data and 100 validation images per class')
    rng = np.random.default_rng(seed)
    training, validation = [], []
    for label in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y == label))
        if len(ids) <= validation_per_class:
            raise ValueError('Each class must retain training examples')
        validation.extend(ids[:validation_per_class]); training.extend(ids[validation_per_class:])
    root = new_directory(output)
    payloads = {'train_images': x, 'train_labels': y.astype(np.int64),
                'test_images': tx, 'test_labels': ty.astype(np.int64),
                'train_ids': np.sort(training).astype(np.int64),
                'validation_ids': np.sort(validation).astype(np.int64),
                'test_ids': np.arange(len(ty), dtype=np.int64)}
    for name, value in payloads.items():
        np.save(root / (name + '.npy'), value, allow_pickle=False)
    classes = classes or [str(i) for i in range(100)]
    if len(classes) != 100 or len(set(classes)) != 100:
        raise ValueError('Expected 100 distinct fine-label names')
    write_json(root / 'manifest.json', {'format': FORMAT, 'seed': seed, 'fixture': fixture,
        'source': source, 'classes': classes, 'counts': {s: len(payloads[s + '_ids']) for s in ('train','validation','test')},
        'files': {name + '.npy': sha256(root / (name + '.npy')) for name in payloads}})
    return root


def prepare_data(source, output, *, seed=0, download=False):
    source = Path(source).expanduser().resolve()
    parquet = source / 'cifar100' / 'train-00000-of-00001.parquet'
    if parquet.is_file():
        import pyarrow.parquet as pq
        def load(name):
            table = pq.read_table(source / 'cifar100' / f'{name}-00000-of-00001.parquet')
            labels = np.asarray(table['fine_label'].to_pylist(), dtype=np.int64)
            images = np.stack([np.asarray(Image.open(io.BytesIO(row['bytes'])).convert('RGB'))
                               for row in table['img'].to_pylist()])
            return images, labels
        x, y = load('train'); tx, ty = load('test')
        import json
        metadata = pq.read_schema(parquet).metadata or {}
        features = json.loads(metadata.get(b'huggingface', b'{}')).get('info', {}).get('features', {})
        classes = features.get('fine_label', {}).get('names')
    else:
        from torchvision.datasets import CIFAR100
        train = CIFAR100(str(source), train=True, download=download)
        test = CIFAR100(str(source), train=False, download=download)
        x, y, tx, ty, classes = train.data, np.array(train.targets), test.data, np.array(test.targets), train.classes
    return prepare_arrays(output, x, y, tx, ty, seed=seed, classes=classes, source=str(source))


class DataStore:
    def __init__(self, root, *, verify=True):
        self.root = Path(root).expanduser().resolve()
        self.manifest = read_json(self.root / 'manifest.json')
        if self.manifest['format'] != FORMAT:
            raise ValueError('Unknown CIFAR-100 split format')
        if verify:
            for name, digest in self.manifest['files'].items():
                if Path(name).name != name or sha256(self.root / name) != digest:
                    raise ValueError(f'Data integrity mismatch: {name}')
        self.identity = sha256(self.root / 'manifest.json')
        self.classes = self.manifest['classes']
        train, val = self.ids('train'), self.ids('validation')
        if np.intersect1d(train, val).size or len(np.unique(np.r_[train, val])) != len(self.array('train_labels')):
            raise ValueError('Invalid training/validation partition')

    def array(self, name):
        return np.load(self.root / (name + '.npy'), mmap_mode='r', allow_pickle=False)

    def ids(self, split):
        if split not in ('train', 'validation', 'test'):
            raise ValueError('Unknown split')
        return self.array(split + '_ids')

    def validate_diagnostic_ids(self, ids):
        ids = np.asarray(ids)
        if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or not len(ids) or
                len(np.unique(ids)) != len(ids) or not np.isin(ids, self.ids('train')).all()):
            raise ValueError('Diagnostic IDs must be unique original IDs from the training split')
        return ids.astype(np.int64)

    def dataset(self, split, processor, *, training=False, ids=None):
        ids = self.ids(split) if ids is None else np.asarray(ids)
        if not np.isin(ids, self.ids(split)).all():
            raise ValueError('Requested dataset IDs cross split boundaries')
        source = 'test' if split == 'test' else 'train'
        return Images(self.array(source + '_images'), self.array(source + '_labels'), ids,
                      make_transform(processor, training=training))


def make_transform(processor, *, training=False):
    from torchvision.transforms import Compose, RandomResizedCrop, RandomHorizontalFlip, Resize, CenterCrop, ToTensor, Normalize
    size = processor.size
    size = size.get('height', size.get('shortest_edge')) if isinstance(size, dict) else size
    if not isinstance(size, int):
        raise ValueError('Expected square ViT image processor')
    if getattr(processor, 'google_vit_recipe', False):
        # Resize in floating point, as in tf.image.resize, before normalization.
        transforms = [ToTensor()]
        transforms += ([RandomResizedCrop(size, scale=(0.05, 1.0), ratio=(0.75, 1.33),
                                          antialias=False), RandomHorizontalFlip()] if training
                       else [Resize((size, size), antialias=False)])
        return Compose([*transforms, Normalize(processor.image_mean, processor.image_std)])
    transforms = ([RandomResizedCrop(size), RandomHorizontalFlip()] if training else [Resize(size), CenterCrop(size)])
    return Compose([*transforms, ToTensor(), Normalize(processor.image_mean, processor.image_std)])


class Images(Dataset):
    def __init__(self, images, labels, ids, transform):
        self.images, self.labels, self.ids, self.transform = images, labels, np.asarray(ids), transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        i = int(self.ids[index])
        return {'pixel_values': self.transform(Image.fromarray(np.asarray(self.images[i]))), 'labels': int(self.labels[i])}


def collate(batch):
    return {'pixel_values': torch.stack([row['pixel_values'] for row in batch]),
            'labels': torch.tensor([row['labels'] for row in batch], dtype=torch.long)}
