"""Forward-only localization and population search on a repair split."""

from dataclasses import dataclass

import numpy as np
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.ux import UX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions

from .core import Model


BIRD_AUTHOR_PSO = {
    'options': {'c1': .41, 'c2': .41, 'w': .8},
    'ftol': 1e-3,
    'ftol_iter': 10,
}


def hidden_neurons(model):
    return [(layer, neuron) for layer, bias in enumerate(model.biases[:-1])
            for neuron in range(len(bias))]


class RepairSpace:
    def __init__(self, model, selected):
        self.model = model
        self.selected = selected
        self.dimensions = sum(model.weights[layer].shape[0] + 1 for layer, _ in selected)

    def offset(self, point):
        weights = [weight.copy() for weight in self.model.weights]
        biases = [bias.copy() for bias in self.model.biases]
        cursor = 0
        for layer, neuron in self.selected:
            width = weights[layer].shape[0]
            weights[layer][:, neuron] += point[cursor:cursor + width]
            biases[layer][neuron] += point[cursor + width]
            cursor += width + 1
        return Model(tuple(weights), tuple(biases), output_relu=self.model.output_relu)

    def scale(self, point):
        weights = [weight.copy() for weight in self.model.weights]
        biases = list(self.model.biases)
        biases[-1] = biases[-1].copy()
        for (layer, neuron), delta in zip(self.selected, point):
            factor = 1 + delta
            if layer == len(weights) - 1:
                # ReLU commutes with nonnegative scaling of the entire affine output.
                weights[layer][:, neuron] *= factor
                biases[layer][neuron] *= factor
            else:
                weights[layer + 1][neuron, :] *= factor
        return Model(tuple(weights), tuple(biases), output_relu=self.model.output_relu)


def shapley_scores(model, wrong, *, permutations, seed):
    neurons = hidden_neurons(model)
    masks = [np.ones(len(bias), dtype=np.float32) for bias in model.biases[:-1]]
    first_hidden = np.maximum(wrong.x @ model.weights[0] + model.biases[0], 0)

    def count_errors():
        value = first_hidden * masks[0]
        for layer in range(1, len(masks)):
            value = np.maximum(value @ model.weights[layer] + model.biases[layer], 0)
            value *= masks[layer]
        logits = value @ model.weights[-1] + model.biases[-1]
        if model.output_relu:
            logits = np.maximum(logits, 0)
        return np.count_nonzero(logits.argmax(axis=1) != wrong.y)

    initial_errors = count_errors()
    rng = np.random.default_rng(seed)
    scores = np.zeros(len(neurons), dtype=np.float64)
    for _ in range(permutations):
        for mask in masks:
            mask.fill(1)
        preceding = initial_errors
        for index in rng.permutation(len(neurons)):
            layer, neuron = neurons[index]
            masks[layer][neuron] = 0
            current = count_errors()
            scores[index] += preceding - current
            preceding = current
    return scores / (permutations * len(wrong.y)), 1 + permutations * len(neurons)


def birdnn_responsibility(activations, correct, *, mode='sum'):
    correct = np.asarray(correct, dtype=bool)
    if mode not in ('sum', 'mean'):
        raise ValueError('responsibility mode must be sum or mean')
    if not correct.any() or correct.all():
        raise ValueError('repair requires at least one originally correct and one wrong sample')
    summarize = np.mean if mode == 'mean' else np.sum
    return np.concatenate([
        np.abs(summarize(layer[correct], axis=0, dtype=np.float64)
               - summarize(layer[~correct], axis=0, dtype=np.float64))
        for layer in activations
    ])


def pso(objective, *, dimensions, population, generations, seed):
    rng = np.random.default_rng(seed)
    position = np.clip(rng.normal(0, .10, (population, dimensions)), -1, 1)
    position[0] = 0
    velocity = rng.uniform(-.15, .15, position.shape)
    best_position = position.copy()
    best_cost = np.full(population, np.inf)
    for iteration in range(generations):
        cost = np.array([objective(candidate) for candidate in position])
        improved = cost < best_cost
        best_cost[improved] = cost[improved]
        best_position[improved] = position[improved]
        if iteration + 1 < generations:
            global_best = best_position[best_cost.argmin()]
            velocity = (.8 * velocity
                        + rng.uniform(0, .41, position.shape) * (best_position - position)
                        + rng.uniform(0, .41, position.shape) * (global_best - position))
            position = np.clip(position + velocity, -1, 1)
    return best_position[best_cost.argmin()].copy()


def _author_pso(objective, *, dimensions, population, generations, seed):
    from pyswarms.single import GlobalBestPSO

    def evaluate_swarm(swarm):
        return np.array([objective(point) for point in swarm])

    random_state = np.random.get_state()
    np.random.seed(seed)
    try:
        optimizer = GlobalBestPSO(
            n_particles=population, dimensions=dimensions, **BIRD_AUTHOR_PSO,
            bounds=(-np.ones(dimensions), np.ones(dimensions)),
            init_pos=np.zeros((population, dimensions)),
        )
        _, best_point = optimizer.optimize(evaluate_swarm, iters=generations, verbose=False)
    finally:
        np.random.set_state(random_state)
    return best_point


@dataclass(frozen=True)
class SearchConfig:
    k: int = 4
    population: int = 24
    generations: int = 32
    permutations: int = 48
    finalists: int = 12
    weight_radius: float = .15
    ns_retention: float = .98
    bird_alpha: float = .5
    bird_responsibility: str = 'sum'
    bird_author: bool = False


@dataclass(frozen=True)
class SearchResult:
    candidates: list[Model]
    selected: list[tuple[int, int]]
    scores: np.ndarray
    dimensions: int
    evaluations: int
    localization_evaluations: int
    localization_sample_forwards: int


class RepairObjective:
    def __init__(self, repair, correct, make_model, limit):
        self.data = repair
        self.correct = correct
        self.n_correct = int(correct.sum())
        self.n_wrong = len(correct) - self.n_correct
        if not self.n_correct or not self.n_wrong:
            raise ValueError('repair requires at least one originally correct and one wrong sample')
        self.make_model = make_model
        self.limit = limit
        self.evaluations = 0
        self.archive = {}

    def evaluate(self, point, *, min_retention=0):
        self.evaluations += 1
        after = self.make_model(point).predict(self.data.x) == self.data.y
        retained = int(np.count_nonzero(self.correct & after))
        recovered = int(np.count_nonzero(~self.correct & after))
        retention, recovery = retained / self.n_correct, recovered / self.n_wrong
        if self.limit and retention >= min_retention and np.any(point):
            key = np.packbits(after).tobytes()
            rank = (retained + recovered, retained)
            if key not in self.archive:
                self.archive[key] = (rank, point.copy())
                if len(self.archive) > self.limit:
                    worst = min(reversed(self.archive), key=lambda item: self.archive[item][0])
                    del self.archive[worst]
        return retention, recovery

    def candidates(self, preferred=None):
        records = sorted(self.archive.values(), key=lambda record: record[0], reverse=True)
        points = [point for _, point in records]
        if preferred is not None and np.any(preferred):
            points = [preferred, *(point for point in points if not np.array_equal(point, preferred))]
        return [self.make_model(point) for point in points[:self.limit]]


def _rank_neurons(model, scores, k, *, include_output=False):
    neurons = hidden_neurons(model)
    if include_output:
        neurons.extend((len(model.biases) - 1, neuron) for neuron in range(len(model.biases[-1])))
    if not 1 <= k <= len(neurons):
        raise ValueError(f'k must be between 1 and {len(neurons)} eligible neurons')
    return [neurons[i] for i in np.argsort(-scores, kind='stable')[:k]]


def nsrepair_search(model, repair, config, *, seed):
    correct = model.predict(repair.x) == repair.y
    if not correct.any() or correct.all():
        raise ValueError('repair requires at least one originally correct and one wrong sample')
    wrong = repair.subset(~correct)
    scores, localization = shapley_scores(model, wrong, permutations=config.permutations, seed=seed)
    selected = _rank_neurons(model, scores, config.k)
    space = RepairSpace(model, selected)
    objective = RepairObjective(repair, correct, space.offset, config.finalists)

    class Problem(ElementwiseProblem):
        def _evaluate(self, point, out, *args, **kwargs):
            retention, recovery = objective.evaluate(point, min_retention=config.ns_retention)
            out['F'] = [1 - recovery, 1 - retention]
            out['G'] = [config.ns_retention - retention]

    radius = config.weight_radius
    rng = np.random.default_rng(seed + 1)
    initial = np.clip(rng.normal(0, .01, (config.population, space.dimensions)), -radius, radius)
    initial[0] = 0
    algorithm = NSGA3(
        get_reference_directions('das-dennis', 2, n_partitions=12),
        pop_size=config.population, sampling=initial, crossover=UX(prob=1.0),
        mutation=PM(prob=.9, eta=20), eliminate_duplicates=False,
    )
    problem = Problem(n_var=space.dimensions, n_obj=2, n_ieq_constr=1, xl=-radius, xu=radius)
    optimization = minimize(problem, algorithm, ('n_gen', config.generations), seed=seed)
    preferred = None
    if optimization.X is not None:
        objectives = np.atleast_2d(optimization.F)
        preferred = np.atleast_2d(optimization.X)[np.lexsort((objectives[:, 1], objectives[:, 0]))[0]]
    return SearchResult(objective.candidates(preferred), selected, scores, space.dimensions,
                        objective.evaluations, 1 + localization,
                        len(correct) + localization * len(wrong.y))


def birdnn_search(model, repair, config, *, seed):
    activations = model.activations(repair.x)
    correct = activations[-1].argmax(axis=1) == repair.y
    layers = activations[1:] if config.bird_author else activations[1:-1]
    scores = birdnn_responsibility(layers, correct, mode=config.bird_responsibility)
    selected = _rank_neurons(model, scores, config.k, include_output=config.bird_author)
    if config.bird_author:
        selected.sort(key=lambda neuron: neuron[0])
    space = RepairSpace(model, selected)
    objective = RepairObjective(repair, correct, space.scale, 0 if config.bird_author else config.finalists)

    def fitness(point):
        retention, recovery = objective.evaluate(point)
        return config.bird_alpha * (1 - retention) + (1 - config.bird_alpha) * (1 - recovery)

    optimize = _author_pso if config.bird_author else pso
    preferred = optimize(fitness, dimensions=config.k, population=config.population,
                         generations=config.generations, seed=seed)
    candidates = [space.scale(preferred)] if config.bird_author else objective.candidates(preferred)
    return SearchResult(candidates, selected, scores, config.k,
                        objective.evaluations, 1, len(correct))
