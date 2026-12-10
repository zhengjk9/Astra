"""DE/rand/1/bin following Storn & Price (1997), equations (2)-(4).

Bound repair, finite budgets and target stopping are explicit framework policies.
All donors come from the previous generation, never partially updated parents.
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np

from ..common.population import initialize_population
from ..common.result import GenerationRecord, OptimizationResult

DEFAULTS = {"population_size": 40, "mutation_factor": 0.8, "crossover_rate": 0.9,
            "max_generations": 200, "boundary": "resample", "target_value": None}


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("DE config must be an object")
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown DE config keys: {', '.join(sorted(map(str, unknown)))}")
    result = {**DEFAULTS, **config}
    for name, minimum in (("population_size", 4), ("max_generations", 0)):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    for name in ("mutation_factor", "crossover_rate", "target_value"):
        value = result[name]
        if name == "target_value" and value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite and numeric")
        result[name] = float(value)
    if not 0 < result["mutation_factor"] <= 2:
        raise ValueError("mutation_factor must be in (0, 2]")
    if not 0 <= result["crossover_rate"] <= 1:
        raise ValueError("crossover_rate must be in [0, 1]")
    if result["boundary"] not in ("resample", "clip", "reflect"):
        raise ValueError("boundary must be resample, clip or reflect")
    return result


def _mutant(parents, target, factor, rng):
    # Draw without replacement from NP-1 indices, mapping around the target.
    donors = rng.choice(len(parents) - 1, size=3, replace=False)
    donors = donors + (donors >= target)
    r1, r2, r3 = donors
    with np.errstate(over="raise", invalid="raise"):
        try:
            return parents[r1] + factor * (parents[r2] - parents[r3])
        except FloatingPointError as error:
            raise ValueError("DE mutation overflow; rescale the search coordinates") from error


def _crossover(target, mutant, rate, rng, active_indices):
    mask = rng.random(len(target)) < rate
    # With fixed coordinates, force a donor coordinate from the movable subspace.
    mask[int(rng.choice(active_indices))] = True
    return np.where(mask, mutant, target)


def minimum_evaluations(config):
    """New objective queries required to initialize a complete population."""
    return validate_config(config)["population_size"]


def optimize(problem, *, rng, config=None):
    """Return a result; objective exceptions propagate and are not penalized away.

    Initialization consumes NP fresh queries. Insufficient initialization budget
    fails before any sampling/evaluation. A partial final generation is allowed
    and explicitly reported, without exceeding the shared evaluation budget.
    """
    config = validate_config({} if config is None else config)
    start_calls = problem.calls
    population = initialize_population(problem, config["population_size"], rng=rng)
    active = problem.space.active_indices
    history = [GenerationRecord(0, True, 0, 0, problem.calls - start_calls, problem.best_value)]
    completed, partial = 0, 0

    def stop_reason():
        if problem.reached_target(config["target_value"]):
            return "target_reached"
        if not len(active):
            return "fixed_space"
        if problem.remaining == 0:
            return "budget_exhausted"
        if completed >= config["max_generations"]:
            return "max_generations"
        return None

    reason = stop_reason()
    while reason is None:
        parents = population.vectors
        next_population = population.copy()
        accepted, trials = 0, 0
        for index in range(len(population)):
            if problem.remaining == 0 or problem.reached_target(config["target_value"]):
                break
            mutant = _mutant(parents, index, config["mutation_factor"], rng)
            trial = _crossover(parents[index], mutant, config["crossover_rate"], rng, active)
            trial = problem.space.repair(trial, strategy=config["boundary"], rng=rng)
            evaluated = problem.evaluate_record(trial)
            accepted += int(next_population.select(index, evaluated, is_better=problem.is_better))
            trials += 1
        full = trials == len(population)
        history.append(GenerationRecord(completed + 1, full, trials, accepted,
                                        problem.calls - start_calls, problem.best_value))
        completed += int(full)
        partial = 0 if full else trials
        population = next_population
        reason = stop_reason()
    return OptimizationResult("differential_evolution", problem.best_vector, problem.best_value,
                              problem.calls - start_calls, problem.calls, completed, partial, reason,
                              population, tuple(history), config)
