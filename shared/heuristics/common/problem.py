"""Objective-independent evaluation, accounting and incumbent selection."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np


class BudgetExhausted(ValueError):
    """No remaining objective queries; compatible with the prior ValueError API."""


@dataclass(frozen=True)
class Evaluation:
    vector: np.ndarray
    value: float
    query: int
    feedback: dict


class VectorProblem:
    """Scalar or named aggregate objective on canonical continuous vectors.

    Construction never evaluates the reference point. Repeated vectors are not
    cached: stochastic objectives may intentionally return different values.
    """

    def __init__(self, space, evaluate_vector, *, max_evaluations, direction="minimize",
                 objective="value", log_path=None):
        if (isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int)
                or max_evaluations < 1):
            raise ValueError("max_evaluations must be a positive integer")
        if direction not in ("minimize", "maximize"):
            raise ValueError("direction must be minimize or maximize")
        if not isinstance(objective, str) or not objective:
            raise ValueError("objective must be a nonempty field name")
        if not callable(evaluate_vector):
            raise ValueError("Objective must be callable")
        self.space, self.objective, self.direction = space, objective, direction
        self._max_evaluations = max_evaluations
        self._evaluate_vector = evaluate_vector
        self._log_path = Path(log_path) if log_path is not None else None
        self._calls, self._best = 0, None

    @property
    def max_evaluations(self):
        return self._max_evaluations

    @property
    def calls(self):
        return self._calls

    @property
    def remaining(self):
        return self.max_evaluations - self.calls

    @property
    def best_vector(self):
        if self._best is None:
            raise ValueError("No successfully evaluated candidate")
        return self._best.vector.copy()

    @property
    def best_value(self):
        return None if self._best is None else self._best.value

    def is_better(self, candidate, incumbent):
        return candidate < incumbent if self.direction == "minimize" else candidate > incumbent

    def reached_target(self, target):
        return (target is not None and self.best_value is not None
                and (self.best_value <= target if self.direction == "minimize" else self.best_value >= target))

    def _log(self, record):
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")

    def evaluate(self, vector):
        return self.evaluate_record(vector).value

    def evaluate_record(self, vector):
        """Return actual evaluated coordinates, for precision-safe populations."""
        if self.remaining <= 0:
            raise BudgetExhausted("Search evaluation budget exhausted")
        canonical = self.space.canonical_vector(vector)
        record = {"query": self.calls + 1, "vector_sha256": self.space.vector_digest(canonical)}
        self._calls += 1
        try:
            response = self._evaluate_vector(canonical.copy())
            feedback = dict(response) if isinstance(response, Mapping) else {self.objective: response}
            value = feedback[self.objective]
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError("Objective feedback must be a finite number")
            value = float(value)
            feedback[self.objective] = value
            json.dumps(feedback, allow_nan=False)
        except BaseException as error:
            self._log({**record, "status": "failed", "error": f"{type(error).__name__}: {error}"})
            raise
        improved = self._best is None or self.is_better(value, self.best_value)
        self._log({**record, "status": "ok", "feedback": feedback, "improved": improved})
        result = Evaluation(canonical.copy(), value, self.calls, deepcopy(feedback))
        if improved:
            self._best = deepcopy(result)
        return result

    def summary(self):
        delta = self.best_vector - self.space.initial_vector
        return {"objective": self.objective, "direction": self.direction,
                "max_evaluations": self.max_evaluations, "evaluations_used": self.calls,
                "best_query": self._best.query, "best_value": self.best_value,
                "best_feedback": deepcopy(self._best.feedback),
                "changed_parameters": int(np.count_nonzero(delta)),
                "delta_l2": float(np.linalg.norm(delta)),
                "selection": "strict improvement; earlier candidate wins ties"}
