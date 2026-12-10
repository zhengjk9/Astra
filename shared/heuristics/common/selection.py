"""Architecture-independent, value-independent parameter subset protocol."""

from __future__ import annotations

import hashlib
import json
from math import prod
from numbers import Integral

import numpy as np

FORMAT = "heuristics.selection.v1"
SELECTORS = {"all", "indices", "ranges", "coordinates", "slices", "mask"}


def parameter_schema(model):
    """Describe logical parameters including names tied to the same Parameter."""
    canonical, aliases, shapes = {}, {}, {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        primary = canonical.setdefault(id(parameter), name)
        aliases[name] = primary
        shapes[name] = list(parameter.shape)
    return {"parameters": shapes, "aliases": aliases}


def _int(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{label} must be an integer")
    return int(value)


def _shape(value):
    if not isinstance(value, (list, tuple)):
        raise ValueError("shape must be a list of dimensions")
    dimensions = [_int(item, "shape dimension") for item in value]
    if any(item < 0 for item in dimensions):
        raise ValueError("shape dimensions must be nonnegative")
    return dimensions


def _positions(target, shape):
    size = prod(shape)
    modes = set(target) & SELECTORS
    if len(modes) != 1:
        raise ValueError("Each target needs exactly one selection mode")
    mode = modes.pop()
    value = target[mode]
    if mode == "all":
        if value is not True:
            raise ValueError("all must be true")
        return np.arange(size, dtype=np.int64)
    if mode == "mask":
        mask = np.asarray(value)
        if list(mask.shape) != shape or mask.dtype.kind != "b":
            raise ValueError("mask must be strictly boolean with the parameter shape")
        return np.flatnonzero(mask.reshape(-1))
    if mode == "indices":
        if not isinstance(value, (list, tuple, np.ndarray)):
            raise ValueError("indices must be a sequence")
        indices = np.array([_int(item, "index") for item in value], dtype=np.int64)
        if np.any(indices < 0) or np.any(indices >= size):
            raise ValueError("Flat index outside parameter")
        return indices
    if mode == "ranges":
        if not isinstance(value, (list, tuple)):
            raise ValueError("ranges must be a list of [start, stop] pairs")
        parts = []
        for interval in value:
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                raise ValueError("Each range must be [start, stop]")
            start, stop = (_int(item, "range endpoint") for item in interval)
            if not 0 <= start < stop <= size:
                raise ValueError("Range must satisfy 0 <= start < stop <= parameter size")
            parts.append(np.arange(start, stop, dtype=np.int64))
        return np.concatenate(parts) if parts else np.array([], dtype=np.int64)
    if mode == "coordinates":
        if not isinstance(value, (list, tuple)):
            raise ValueError("coordinates must be a list of index tuples")
        indices = []
        for coordinate in value:
            if not isinstance(coordinate, (list, tuple)) or len(coordinate) != len(shape):
                raise ValueError("Coordinate rank must match parameter rank")
            coordinate = tuple(_int(item, "coordinate") for item in coordinate)
            if any(index < 0 or index >= limit for index, limit in zip(coordinate, shape)):
                raise ValueError("Coordinate outside parameter")
            indices.append(int(np.ravel_multi_index(coordinate, tuple(shape))) if shape else 0)
        return np.array(indices, dtype=np.int64)
    # Slices are Cartesian products over logical tensor axes, not NumPy's
    # pairwise advanced indexing. Integer axes keep no ambiguity about neurons.
    if not isinstance(value, (list, tuple)) or len(value) != len(shape):
        raise ValueError("slices must specify every parameter axis")
    axes = []
    for item, limit in zip(value, shape):
        if item is None:
            axes.append(np.arange(limit, dtype=np.int64))
        elif isinstance(item, (list, tuple)):
            if len(item) not in (2, 3):
                raise ValueError("Slice must be [start, stop] or [start, stop, step]")
            start, stop = (_int(part, "slice endpoint") for part in item[:2])
            step = _int(item[2], "slice step") if len(item) == 3 else 1
            if not 0 <= start < stop <= limit or step <= 0:
                raise ValueError("Slice endpoints out of bounds or step not positive")
            axes.append(np.arange(start, stop, step, dtype=np.int64))
        else:
            index = _int(item, "axis index")
            if not 0 <= index < limit:
                raise ValueError("Axis index outside parameter")
            axes.append(np.array([index], dtype=np.int64))
    # Accumulate flat offsets without allocating an array of the whole tensor.
    indices = np.array([0], dtype=np.int64)
    for axis, limit in zip(axes, shape):
        indices = (indices[:, None] * limit + axis[None, :]).reshape(-1)
    return indices


def normalize_selection(model, selection=None, *, parameters=None):
    """Return canonical JSON using only names, shapes, aliases and flat indices.

    Repeated/overlapping entries form a union. Ordered model parameters and
    ascending logical C-order indices define the search vector unambiguously.
    ``parameters`` is the legacy whole-tensor shorthand.
    """
    schema = parameter_schema(model)
    if selection is not None and parameters is not None:
        raise ValueError("selection and parameters are mutually exclusive")
    if parameters is not None:
        if isinstance(parameters, str):
            raise ValueError("parameters must be a sequence of names")
        names = list(parameters)
        if not names or any(not isinstance(name, str) or name not in schema["parameters"] for name in names):
            raise ValueError("Expected nonempty, known parameter names")
        if len(set(names)) != len(names):
            raise ValueError("Duplicate parameter names")
        selection = {"format": FORMAT, "targets": [
            {"parameter": name, "shape": schema["parameters"][name], "all": True} for name in names]}
    if selection is None:
        selection = {"format": FORMAT, "all": True}
    if (not isinstance(selection, dict) or selection.get("format") != FORMAT
            or set(selection) - {"format", "all", "targets", "schema"}):
        raise ValueError(f"Expected a {FORMAT} selection object with known fields")
    if "schema" in selection and selection["schema"] != schema:
        raise ValueError("Selection schema does not match this model's parameters/aliases")
    if ("all" in selection) == ("targets" in selection):
        raise ValueError("Specify exactly one of all or targets")
    if "all" in selection:
        if selection["all"] is not True:
            raise ValueError("all must be true")
        targets = [{"parameter": name, "shape": list(param.shape), "all": True}
                   for name, param in model.named_parameters() if param.numel()]
    else:
        targets = selection["targets"]
        if not isinstance(targets, list) or not targets:
            raise ValueError("targets must be a nonempty list")
    combined = {}
    for target in targets:
        if not isinstance(target, dict) or set(target) - ({"parameter", "shape"} | SELECTORS):
            raise ValueError("Unknown target fields")
        name = target.get("parameter")
        if not isinstance(name, str) or name not in schema["parameters"]:
            raise ValueError(f"Unknown parameter: {name}")
        shape = _shape(target.get("shape"))
        if shape != schema["parameters"][name]:
            raise ValueError(f"Parameter shape mismatch: {name}")
        indices = _positions(target, shape)
        if not len(indices):
            raise ValueError(f"Selection is empty for parameter: {name}")
        primary = schema["aliases"][name]
        combined.setdefault(primary, []).append(indices)
    normalized = []
    for name, parameter in model.named_parameters():
        if name not in combined:
            continue
        indices = np.unique(np.concatenate(combined[name]))
        entry = {"parameter": name, "shape": list(parameter.shape)}
        entry.update({"all": True} if len(indices) == parameter.numel() else {"indices": indices.tolist()})
        normalized.append(entry)
    if not normalized:
        raise ValueError("Selection must contain at least one parameter element")
    return {"format": FORMAT, "schema": schema, "targets": normalized}


def selection_digest(selection):
    payload = json.dumps(selection, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()
