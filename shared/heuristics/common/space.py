"""Map arbitrary named parameter subsets to isolated candidate model copies."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math

import numpy as np
import torch

from .box import BoxSpace
from .selection import normalize_selection, parameter_schema, selection_digest

SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}


def _bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _equal(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
            and torch.equal(_bytes(left), _bytes(right)))


def model_state_digest(model):
    """Hash parameters and all registered buffers, including nonpersistent ones."""
    digest = hashlib.sha256()
    digest.update(json.dumps(parameter_schema(model), sort_keys=True).encode())
    for kind, tensors in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, tensor in tensors:
            header = [kind, name, list(tensor.shape), str(tensor.dtype)]
            digest.update(json.dumps(header, separators=(",", ":")).encode())
            digest.update(_bytes(tensor).numpy().tobytes())
    return digest.hexdigest()


def _check_storage(model):
    """Support tied Parameter objects; reject ambiguous distinct storage views."""
    owners = {}
    for kind, tensors in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, tensor in tensors:
            if tensor.layout != torch.strided or tensor.device.type == "meta" or tensor.is_quantized:
                raise ValueError(f"Only materialized dense tensor state is supported: {name}")
            if not tensor.numel():
                continue
            key = (str(tensor.device), tensor.untyped_storage().data_ptr())
            previous = owners.get(key)
            if previous is not None and (previous[0] == "parameter" or kind == "parameter"):
                raise ValueError(f"Distinct tensors share parameter storage: {previous[1]} and {name}; "
                                 "use a single tied Parameter or independent storage")
            owners[key] = (kind, name)


def _copy_model(model, *, expected_digest=None):
    """Require custom deepcopy implementations to preserve and isolate state."""
    expected_digest = model_state_digest(model) if expected_digest is None else expected_digest
    copied = deepcopy(model)
    if not isinstance(copied, torch.nn.Module):
        raise ValueError("Model deepcopy must return an independent nn.Module")
    if {id(module) for module in model.modules()} & {id(module) for module in copied.modules()}:
        raise ValueError("Model deepcopy shares modules with its source")

    def storage_keys(module):
        return {(str(tensor.device), tensor.untyped_storage().data_ptr())
                for tensor in (*module.parameters(), *module.buffers()) if tensor.numel()}

    if storage_keys(model) & storage_keys(copied):
        raise ValueError("Model deepcopy shares tensor storage with its source")
    if model_state_digest(copied) != expected_digest:
        raise ValueError("Model deepcopy changed parameter or buffer state")
    return copied


class WeightSpace(BoxSpace):
    """Architecture-neutral parameter coordinates; models are copied to CPU/eval.

    Selection is independent of starting values. Logical C-order indexing works
    for dense tensors of any rank, including scalars and noncontiguous tensors.
    Actual parameter precision is retained, including mixed floating dtypes.
    """

    def __init__(self, model, *, selection=None, parameters=None, radius=0.01):
        if not isinstance(model, torch.nn.Module):
            raise TypeError("starting_model must be an nn.Module with loaded weights")
        if isinstance(radius, bool) or not math.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive")
        _check_storage(model)  # Deepcopy can hide distinct overlapping storages.
        self.radius = float(radius)
        self._selection = normalize_selection(model, selection, parameters=parameters)
        self._model = _copy_model(model).cpu().eval()
        if parameter_schema(self._model) != self._selection["schema"]:
            raise ValueError("Model copy changed parameter names/shapes or tied aliases")
        named = dict(self._model.named_parameters())
        self._layout, self._indices, self._dtypes = [], {}, {}
        vectors, lower, upper, offset = [], [], [], 0
        for target in self._selection["targets"]:
            name = target["parameter"]
            parameter = named[name]
            if parameter.dtype not in SUPPORTED_DTYPES or not torch.isfinite(parameter).all():
                raise ValueError(f"Selected parameter must be finite real floating weights: {name}")
            indices = (np.arange(parameter.numel(), dtype=np.int64) if target.get("all")
                       else np.asarray(target["indices"], dtype=np.int64))
            initial = parameter.detach().reshape(-1).double().numpy()[indices].copy()
            lo, hi = initial - self.radius, initial + self.radius
            limit = torch.finfo(parameter.dtype).max
            if (not np.isfinite(lo).all() or not np.isfinite(hi).all()
                    or np.any(lo < -limit) or np.any(hi > limit)):
                raise ValueError(f"Search bounds must fit parameter dtype: {name}")
            lo_t = torch.from_numpy(lo).to(parameter.dtype)
            hi_t = torch.from_numpy(hi).to(parameter.dtype)
            mask = lo_t.double() < torch.from_numpy(lo)
            lo_t[mask] = torch.nextafter(lo_t[mask], torch.full_like(lo_t[mask], float("inf")))
            mask = hi_t.double() > torch.from_numpy(hi)
            hi_t[mask] = torch.nextafter(hi_t[mask], torch.full_like(hi_t[mask], float("-inf")))
            # The float64 addition/subtraction itself can round outward before
            # casting (notably for float64 parameters). Enforce the radius on
            # the actual representable weight delta as well.
            mask = torch.from_numpy(initial) - lo_t.double() > self.radius
            lo_t[mask] = torch.nextafter(lo_t[mask], torch.full_like(lo_t[mask], float("inf")))
            mask = hi_t.double() - torch.from_numpy(initial) > self.radius
            hi_t[mask] = torch.nextafter(hi_t[mask], torch.full_like(hi_t[mask], float("-inf")))
            count = len(indices)
            self._indices[name], self._dtypes[name] = indices, parameter.dtype
            self._layout.append({"name": name, "shape": list(parameter.shape),
                                 "start": offset, "stop": offset + count,
                                 "dtype": str(parameter.dtype).removeprefix("torch."),
                                 **({"all": True} if target.get("all") else {"indices": indices.tolist()})})
            vectors.append(initial)
            lower.append(lo_t.double().numpy())
            upper.append(hi_t.double().numpy())
            offset += count
        dtype = "float32" if set(self._dtypes.values()) == {torch.float32} else "float64"
        super().__init__(np.concatenate(lower), np.concatenate(upper),
                         initial=np.concatenate(vectors), dtype=dtype)
        self._starting_digest = model_state_digest(self._model)

    @property
    def selection(self):
        return deepcopy(self._selection)

    @property
    def starting_digest(self):
        return self._starting_digest

    def canonical_vector(self, vector):
        array = super().canonical_vector(vector)
        for entry in self._layout:
            section = slice(entry["start"], entry["stop"])
            array[section] = torch.from_numpy(array[section].copy()).to(
                self._dtypes[entry["name"]]).double().numpy()
        return array

    def sample(self, rng, count=None):
        values = super().sample(rng, count=count)
        return (self.canonical_vector(values) if count is None
                else np.stack([self.canonical_vector(row) for row in values]))

    def build_model(self, vector):
        canonical = self.canonical_vector(vector)
        model = _copy_model(self._model, expected_digest=self._starting_digest)
        named = dict(model.named_parameters())
        with torch.no_grad():
            for entry in self._layout:
                name = entry["name"]
                flat = named[name].detach().contiguous().view(-1).clone()
                values = torch.from_numpy(canonical[entry["start"]:entry["stop"]].copy()).to(named[name].dtype)
                flat[torch.from_numpy(self._indices[name])] = values
                named[name].copy_(flat.reshape(named[name].shape))
        return model

    def assert_preserved(self, model):
        """Audit every unselected parameter element and registered buffer exactly."""
        if parameter_schema(model) != self._selection["schema"]:
            raise ValueError("Candidate parameter schema/aliases changed")
        current = dict(model.named_parameters())
        for name, original in self._model.named_parameters():
            value = current[name]
            if value.dtype != original.dtype:
                raise ValueError(f"Candidate parameter dtype changed: {name}")
            mask = torch.ones(original.numel(), dtype=torch.bool)
            if name in self._indices:
                mask[torch.from_numpy(self._indices[name])] = False
            if not _equal(original.detach().reshape(-1)[mask], value.detach().cpu().reshape(-1)[mask]):
                raise ValueError(f"Unselected parameter elements changed: {name}")
        before, after = dict(self._model.named_buffers()), dict(model.named_buffers())
        if set(before) != set(after) or any(not _equal(value, after[name]) for name, value in before.items()):
            raise ValueError("Candidate buffers changed")

    def evaluate_model(self, vector, evaluator):
        """Use an isolated, eval-mode model; callbacks may not mutate its state."""
        candidate = self.build_model(vector)
        before = model_state_digest(candidate)
        with torch.no_grad():
            feedback = evaluator(candidate)
        if model_state_digest(candidate) != before:
            raise ValueError("Objective callback modified candidate parameters or buffers")
        return feedback

    def metadata(self):
        dtypes = {entry["dtype"] for entry in self._layout}
        return {"representation": "absolute_weights", "model_dtype": next(iter(dtypes)) if len(dtypes) == 1 else "mixed",
                "dimension": self.dimension, "radius": self.radius,
                "bounds": "initial +/- radius; endpoints rounded inward to each parameter dtype",
                "parameters": deepcopy(self._layout), "selection_sha256": selection_digest(self._selection),
                "starting_state_sha256": self.starting_digest}
