"""NumPy-only bounded continuous coordinates shared by population algorithms."""

from __future__ import annotations

import hashlib

import numpy as np


class BoxSpace:
    """Finite box, optional fixed coordinates and an unevaluated reference.

    Public coordinates are float64; dtype is the actual objective's precision.
    Bounds round inward. Evaluation rejects invalid vectors; repair is explicit.
    """

    def __init__(self, lower, upper, *, initial=None, dtype="float64"):
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("Space dtype must be float32 or float64")
        lower, upper = self._numeric(lower), self._numeric(upper)
        if not len(lower) or lower.shape != upper.shape or np.any(lower > upper):
            raise ValueError("Bounds must be nonempty matching vectors with lower <= upper")
        limit = np.finfo(self.dtype).max
        if np.any(lower < -limit) or np.any(upper > limit):
            raise ValueError("Bounds must fit the space dtype")
        self._lower = lower.astype(self.dtype)
        self._upper = upper.astype(self.dtype)
        rounded_out = self._lower.astype(np.float64) < lower
        self._lower[rounded_out] = np.nextafter(self._lower[rounded_out], self.dtype.type(np.inf))
        rounded_out = self._upper.astype(np.float64) > upper
        self._upper[rounded_out] = np.nextafter(self._upper[rounded_out], self.dtype.type(-np.inf))
        self._lower, self._upper = self._lower.astype(np.float64), self._upper.astype(np.float64)
        with np.errstate(over="ignore"):
            width = self._upper - self._lower
        if np.any(width < 0) or not np.isfinite(width).all():
            raise ValueError("Bounds must contain representable values and finite widths")
        reference = self._lower + width / 2 if initial is None else initial
        self._initial = self.canonical_vector(reference)

    @staticmethod
    def _numeric(value):
        array = np.asarray(value)
        if array.ndim != 1 or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError("Expected a finite one-dimensional numeric vector")
        converted = array.astype(np.float64)
        if not np.isfinite(converted).all():
            raise ValueError("Coordinates must fit float64")
        return converted

    @property
    def dimension(self):
        return len(self._lower)

    @property
    def initial_vector(self):
        return self._initial.copy()

    @property
    def lower(self):
        return self._lower.copy()

    @property
    def upper(self):
        return self._upper.copy()

    @property
    def active_indices(self):
        return np.flatnonzero(self._upper > self._lower)

    def canonical_vector(self, vector):
        array = self._numeric(vector)
        if array.shape != self._lower.shape:
            raise ValueError(f"Candidate must have dimension {self.dimension}")
        if np.any(array < self._lower) or np.any(array > self._upper):
            raise ValueError("Candidate must be within search bounds")
        return array.astype(self.dtype).astype(np.float64)

    def sample(self, rng, count=None):
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
            raise ValueError("Sample count must be a positive integer")
        shape = (self.dimension,) if count is None else (count, self.dimension)
        values = rng.uniform(self._lower, self._upper, size=shape)
        return values.astype(self.dtype).astype(np.float64)

    def repair(self, vector, *, strategy="resample", rng=None):
        """Repair out-of-box coordinates only; NaN/Inf are never repaired."""
        if strategy not in ("resample", "clip", "reflect"):
            raise ValueError("Unknown boundary strategy")
        array = self._numeric(vector)
        if array.shape != self._lower.shape:
            raise ValueError(f"Candidate must have dimension {self.dimension}")
        outside = (array < self._lower) | (array > self._upper)
        if strategy == "clip":
            array = np.clip(array, self._lower, self._upper)
        elif strategy == "resample":
            if rng is None:
                raise ValueError("resample repair requires an explicit rng")
            if outside.any():
                array[outside] = rng.uniform(self._lower[outside], self._upper[outside])
        else:
            width = self._upper - self._lower
            fixed = width == 0
            array[fixed] = self._lower[fixed]
            moving = outside & ~fixed
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    offset = np.remainder(array[moving] - self._lower[moving], 2 * width[moving])
                    array[moving] = self._lower[moving] + np.where(
                        offset <= width[moving], offset, 2 * width[moving] - offset)
            except FloatingPointError as error:
                raise ValueError("Reflection overflow; rescale the search coordinates") from error
            array = np.clip(array, self._lower, self._upper)
        return self.canonical_vector(array)

    def vector_digest(self, vector):
        canonical = self.canonical_vector(vector)
        return hashlib.sha256(canonical.astype(self.dtype.newbyteorder("<")).tobytes()).hexdigest()

    def metadata(self):
        return {"representation": "continuous_box", "dtype": self.dtype.name,
                "dimension": self.dimension, "lower": self._lower.tolist(),
                "upper": self._upper.tolist(), "initial": self._initial.tolist()}
