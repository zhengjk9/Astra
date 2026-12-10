"""Portable result and compact generation history for population optimizers."""

from dataclasses import asdict, dataclass

import numpy as np

from .population import Population


@dataclass(frozen=True)
class GenerationRecord:
    generation: int
    complete: bool
    trials: int
    accepted: int
    evaluations: int
    best_value: float


@dataclass(frozen=True)
class OptimizationResult:
    algorithm: str
    best_vector: np.ndarray
    best_value: float
    evaluations: int
    total_evaluations: int
    generations_completed: int
    trials_in_partial_generation: int
    stop_reason: str
    population: Population
    history: tuple[GenerationRecord, ...]
    config: dict

    def to_dict(self, *, include_population=False):
        result = {"algorithm": self.algorithm, "best_vector": self.best_vector.tolist(),
                  "best_value": self.best_value, "evaluations": self.evaluations,
                  "total_evaluations": self.total_evaluations,
                  "generations_completed": self.generations_completed,
                  "trials_in_partial_generation": self.trials_in_partial_generation,
                  "stop_reason": self.stop_reason, "config": dict(self.config),
                  "history": [asdict(item) for item in self.history]}
        if include_population:
            result["population"] = self.population.vectors.tolist()
            result["population_values"] = self.population.values.tolist()
        return result
