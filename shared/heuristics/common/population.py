"""Evaluated populations with owned arrays and explicit pairwise selection."""

import numpy as np

from .problem import BudgetExhausted


class Population:
    def __init__(self, vectors, values):
        self._vectors = np.asarray(vectors, dtype=np.float64).copy()
        self._values = np.asarray(values, dtype=np.float64).copy()
        if (self._vectors.ndim != 2 or not all(self._vectors.shape)
                or self._values.shape != (len(self._vectors),)
                or not np.isfinite(self._vectors).all() or not np.isfinite(self._values).all()):
            raise ValueError("Population requires finite matching vectors and values")

    def __len__(self):
        return len(self._values)

    @property
    def vectors(self):
        return self._vectors.copy()

    @property
    def values(self):
        return self._values.copy()

    def copy(self):
        return Population(self._vectors, self._values)

    def select(self, index, trial, *, is_better):
        """Replace only this parent on strict improvement, retaining ties."""
        if not 0 <= index < len(self):
            raise ValueError("Population index out of range")
        vector = np.asarray(trial.vector, dtype=np.float64)
        if (vector.shape != self._vectors[index].shape or not np.isfinite(vector).all()
                or not np.isfinite(trial.value)):
            raise ValueError("Invalid evaluated trial")
        if is_better(trial.value, self._values[index]):
            self._vectors[index], self._values[index] = vector, trial.value
            return True
        return False


def initialize_population(problem, size, *, rng):
    """Uniform independent initialization; require the whole initial budget."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("Population size must be a positive integer")
    if problem.remaining < size:
        raise BudgetExhausted(f"Initialization needs {size} evaluations; only {problem.remaining} remain")
    vectors = problem.space.sample(rng, count=size)
    values = np.empty(size, dtype=np.float64)
    for index, vector in enumerate(vectors):
        evaluated = problem.evaluate_record(vector)
        vectors[index], values[index] = evaluated.vector, evaluated.value
    return Population(vectors, values)
