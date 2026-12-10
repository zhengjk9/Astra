from dataclasses import dataclass
import gzip
import hashlib
from pathlib import Path
import struct
from urllib.request import urlopen

import numpy as np


SPLIT_SEED = 1729
MNIST_URL = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
FILES = {
    'train-images-idx3-ubyte.gz': 'f68b3c2dcbeaaa9fbdd348bbdeb94873',
    'train-labels-idx1-ubyte.gz': 'd53e105ee54ea40749a09fcbcd1e9432',
    't10k-images-idx3-ubyte.gz': '9fb629c4189551a2d022fa330f9573f3',
    't10k-labels-idx1-ubyte.gz': 'ec29112dd5afa0611ce80d1b7f02629c',
}


@dataclass(frozen=True)
class Dataset:
    x: np.ndarray
    y: np.ndarray

    def subset(self, index):
        return Dataset(self.x[index], self.y[index])


@dataclass(frozen=True)
class Model:
    weights: tuple[np.ndarray, ...]
    biases: tuple[np.ndarray, ...]
    output_relu: bool = False

    @classmethod
    def random(cls, widths, seed, *, output_relu=False):
        rng = np.random.default_rng(seed)
        shapes = list(zip(widths, widths[1:]))
        weights = tuple(rng.standard_normal((src, dst), dtype=np.float32)
                        * np.float32(np.sqrt(2 / src)) for src, dst in shapes)
        biases = tuple(np.zeros(dst, dtype=np.float32) for _, dst in shapes)
        return cls(weights, biases, output_relu=output_relu)

    def activations(self, x):
        values = [x]
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            output = values[-1] @ weight + bias
            if self.output_relu or index < len(self.weights) - 1:
                output = np.maximum(output, 0)
            values.append(output)
        return values

    def predict(self, x):
        return self.activations(x)[-1].argmax(axis=1)

    def save(self, path):
        arrays = {f'w{i}': weight for i, weight in enumerate(self.weights)}
        arrays.update({f'b{i}': bias for i, bias in enumerate(self.biases)})
        if self.output_relu:
            arrays['output_relu'] = np.array(True)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            count = sum(name.startswith('w') for name in arrays.files)
            return cls(tuple(arrays[f'w{i}'] for i in range(count)),
                       tuple(arrays[f'b{i}'] for i in range(count)),
                       output_relu=bool(arrays.get('output_relu', False)))


def split_indices(size, seed=SPLIT_SEED, repair_size=6000, val_size=6000):
    if min(repair_size, val_size) < 1 or repair_size + val_size >= size:
        raise ValueError('train, repair and validation splits must be nonempty')
    shuffled = np.random.default_rng(seed).permutation(size)
    return tuple(np.split(shuffled, [size - repair_size - val_size, size - val_size]))


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _idx_payload(root, filename, magic):
    path = root / filename
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(MNIST_URL + filename, timeout=45) as response:
            data = response.read()
        if hashlib.md5(data, usedforsecurity=False).hexdigest() != FILES[filename]:
            raise ValueError(f'MNIST checksum mismatch: {filename}')
        root.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != FILES[filename]:
        raise ValueError(f'MNIST checksum mismatch: {path}')
    decoded = gzip.decompress(data)
    header_magic, count = struct.unpack_from('>II', decoded)
    if header_magic != magic:
        raise ValueError(f'Unexpected IDX magic: {filename}')
    return decoded, count


def load_mnist(root, *, test=False):
    root = Path(root)
    prefix = 't10k' if test else 'train'
    images, size = _idx_payload(root, f'{prefix}-images-idx3-ubyte.gz', 2051)
    labels, label_size = _idx_payload(root, f'{prefix}-labels-idx1-ubyte.gz', 2049)
    if size != label_size or struct.unpack_from('>II', images, 8) != (28, 28):
        raise ValueError('MNIST image and label dimensions do not match')
    pixels = np.frombuffer(images, dtype=np.uint8, offset=16).reshape(size, 784)
    return Dataset(pixels.astype(np.float32) / 255,
                   np.frombuffer(labels, dtype=np.uint8, offset=8))


def metrics(before, after):
    correct = int(before.sum())
    wrong = len(before) - correct
    retained = int(np.count_nonzero(before & after))
    recovered = int(np.count_nonzero(~before & after))
    return {
        'n': len(before), 'original_correct': correct, 'original_wrong': wrong,
        'retained': retained, 'recovered': recovered, 'regressed': correct - retained,
        'initial_accuracy': correct / len(before),
        'accuracy': (retained + recovered) / len(before),
        'delta_pp': 100 * (recovered - (correct - retained)) / len(before),
        'retention': retained / correct if correct else None,
        'recovery': recovered / wrong if wrong else None,
    }
