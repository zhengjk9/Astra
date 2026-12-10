"""Backward-compatible weight/model adapter over the generic vector problem."""

from copy import deepcopy

from .problem import VectorProblem

OBJECTIVES = {"score": "maximize", "accuracy": "maximize", "cross_entropy": "minimize"}


class SearchProblem(VectorProblem):
    """Preserve the MNIST aggregate-feedback API; algorithms need no model APIs."""

    def __init__(self, space, evaluate_model, *, max_evaluations, objective="score",
                 log_path=None, diagnostic=None):
        if objective not in OBJECTIVES:
            raise ValueError(f"Unknown objective: {objective}")
        self.diagnostic = deepcopy(diagnostic)
        super().__init__(space, lambda vector: space.evaluate_model(vector, evaluate_model),
                         max_evaluations=max_evaluations, objective=objective,
                         direction=OBJECTIVES[objective], log_path=log_path)
