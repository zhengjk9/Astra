"""Public model/selection handoff, independent of the upstream selector and task."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .common.problem import VectorProblem
from .common.registry import load_optimizer
from .common.space import WeightSpace


@dataclass
class WeightOptimizationResult:
    model: object
    optimization: object
    summary: dict
    selection: dict


class WeightSearch:
    """Validated search plan, reusable with model scoring callbacks.

    Preparing a plan does not evaluate data or create run directories. A fresh
    run evaluates the supplied starting model first and keeps it on ties.
    """

    def __init__(self, starting_model, *, selection=None, parameters=None,
                 algorithm="differential_evolution", algorithm_config=None,
                 radius=0.01, max_evaluations=3073, seed=0):
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if (isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int)
                or max_evaluations < 1):
            raise ValueError("max_evaluations must be a positive integer")
        self.algorithm, self.seed, self.max_evaluations = algorithm, seed, max_evaluations
        self.optimizer = load_optimizer(algorithm)
        self.config = self.optimizer.validate_config({} if algorithm_config is None else deepcopy(algorithm_config))
        import json
        if not isinstance(self.config, dict):
            raise ValueError("validate_config() must return a JSON object")
        json.dumps(self.config, allow_nan=False)
        minimum = getattr(self.optimizer, "minimum_evaluations", None)
        if minimum is not None and max_evaluations > 1 and max_evaluations - 1 < minimum(self.config):
            raise ValueError("Insufficient budget after the starting-model query: "
                             f"{algorithm} requires at least {minimum(self.config) + 1} total evaluations")
        self.space = WeightSpace(starting_model, selection=selection, parameters=parameters, radius=radius)

    def run(self, evaluate_model, *, direction="minimize", objective="value", log_path=None, diagnostic=None):
        problem = VectorProblem(self.space, lambda vector: self.space.evaluate_model(vector, evaluate_model),
                                max_evaluations=self.max_evaluations, direction=direction,
                                objective=objective, log_path=log_path)
        if diagnostic is not None:
            problem.diagnostic = deepcopy(diagnostic)
        problem.evaluate(self.space.initial_vector)
        optimization = None
        if problem.remaining:
            optimization = self.optimizer.optimize(problem, rng=np.random.default_rng(self.seed),
                                                    config=deepcopy(self.config))
        model = self.space.build_model(problem.best_vector)
        self.space.assert_preserved(model)
        return WeightOptimizationResult(model, optimization, problem.summary(), self.space.selection)


def optimize_weights(starting_model, evaluate_model, *, selection=None, parameters=None,
                     algorithm="differential_evolution", algorithm_config=None, radius=0.01,
                     max_evaluations=3073, seed=0, direction="minimize", objective="value", log_path=None):
    """One-call API: external model + independent selection + task-owned scorer."""
    plan = WeightSearch(starting_model, selection=selection, parameters=parameters, algorithm=algorithm,
                        algorithm_config=algorithm_config, radius=radius,
                        max_evaluations=max_evaluations, seed=seed)
    return plan.run(evaluate_model, direction=direction, objective=objective, log_path=log_path)
