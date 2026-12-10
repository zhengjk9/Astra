"""Class-conditional fault localization and forward-only SNES on cached ViT CLS features."""
import numpy as np

from shared.heuristics.gen12_snes.engine.snes import PersistentSNES


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _dataset(x, y, features, classes):
    x, y = np.asarray(x, dtype=np.float32), np.asarray(y)
    if x.ndim != 2 or x.shape[1] != features or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected a finite, nonempty matrix of CLS features')
    if y.shape != (len(x),) or y.dtype.kind not in 'iu' or np.any((y < 0) | (y >= classes)):
        raise ValueError('Invalid class labels')
    return x, y.astype(np.intp, copy=False)


def _mask(value, shape):
    if value is None:
        return np.ones(shape, bool)
    value = np.asarray(value)
    if value.shape != shape or value.dtype != bool:
        raise ValueError('Permissions must be boolean masks matching the parameter shape')
    return value


def _training_covariance(x):
    """Centered CLS covariance, regularized in squared activation units."""
    mean = x.mean(axis=0, dtype=np.float64)
    cov = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
    for start in range(0, len(x), 2048):
        centered = x[start:start + 2048] - mean
        cov += centered.T @ centered
    cov /= len(x)
    ridge = .1 * cov.diagonal().mean()
    # A constant feature matrix has a zero centered contrast. Keep its solve defined.
    cov.flat[::len(mean) + 1] += ridge if ridge > 0 else 1.
    return mean, cov


def _locate(x, y, predictions, allowed, k, *, whitening=None):
    """Gen11-style global/local activation contrasts, with class confusion mass."""
    wrong = y != predictions
    classes, width = allowed.shape
    scale = np.maximum(x.std(axis=0, dtype=np.float64), 1e-6)
    global_contrast = np.zeros(x.shape[1])
    if wrong.any() and (~wrong).any():
        global_contrast = np.abs(x[wrong].mean(0) - x[~wrong].mean(0)) / scale
    scores = np.zeros((classes, width), np.float64)
    directions = np.zeros_like(scores)
    for c in range(classes):
        missed = (y == c) & wrong
        spurious = (predictions == c) & wrong
        good = (y == c) & ~wrong
        fn, fp = int(missed.sum()), int(spurious.sum())
        if fn + fp == 0:
            continue
        local = global_contrast
        if fn and good.any():
            local = np.abs(x[missed].mean(0) - x[good].mean(0)) / scale
        # Shrink sparse class estimates toward the global right/wrong contrast.
        strength = min(fn, int(good.sum()))
        blend = .5 * strength / (strength + 2.)
        scores[c, :-1] = np.sqrt(fn + fp) * ((1 - blend) * global_contrast + blend * local)
        scores[c, -1] = abs(fn - fp) / np.sqrt(fn + fp)
        # A shared contrast direction supplements the independent SNES coordinates.
        contrast = x[missed].sum(0, dtype=np.float64) - x[spurious].sum(0, dtype=np.float64)
        imbalance = (fn - fp) / (fn + fp)
        if whitening is None:
            directions[c, :-1] = np.tanh(contrast / ((fn + fp) * scale))
        else:
            directions[c, :-1] = contrast / (fn + fp) - imbalance * whitening[0]
        directions[c, -1] = imbalance
    if whitening is not None:
        # Whiten the contrast in feature coordinates, then map it back as a
        # weight direction. The combined operation is the inverse-covariance solve.
        directions[:, :-1] = np.linalg.solve(whitening[1], directions[:, :-1].T).T
    eligible = np.flatnonzero(allowed)
    chosen = eligible[np.argsort(-scores.ravel()[eligible], kind='stable')[:k]]
    rows, cols = np.unravel_index(chosen, allowed.shape)
    if whitening is not None:
        # Express the centered response with the exported raw CLS classifier.
        # Only the columns actually available to each class contribute to its offset.
        weight = cols < x.shape[1]
        wr, wc = rows[weight], cols[weight]
        offsets = np.bincount(wr, weights=directions[wr, wc] * whitening[0][wc], minlength=classes)
        directions[:, -1] -= offsets
    return rows, cols, directions[rows, cols]


def _metrics(logits, y, originally_correct):
    correct = logits.argmax(1) == y
    margin_logits = logits.astype(np.float64) - logits.max(1, keepdims=True)
    ce = np.log(np.exp(margin_logits).sum(1)) - margin_logits[np.arange(len(y)), y]
    fixed = int(np.sum(correct & ~originally_correct))
    broken = int(np.sum(~correct & originally_correct))
    return dict(accuracy=float(correct.mean()), cross_entropy=float(ce.mean()), count=len(y),
                fixed=fixed, broken=broken, score=fixed-broken)


def _bounds(origin, radius):
    # Enforce the radius even after casting back to checkpoint precision.
    lo = origin.astype(np.float64) - radius
    hi = origin.astype(np.float64) + radius
    low, high = lo.astype(origin.dtype), hi.astype(origin.dtype)
    low = np.where(low.astype(np.float64) < lo, np.nextafter(low, np.inf, dtype=origin.dtype), low)
    high = np.where(high.astype(np.float64) > hi, np.nextafter(high, -np.inf, dtype=origin.dtype), high)
    return low, high


def _modified_values(base, origin, theta, direction, radius):
    low, high = _bounds(origin, radius)
    step = radius * np.tanh(theta[:-1] + direction * theta[-1])
    return np.clip((base + step).astype(base.dtype), low, high)


def _risk_weights(logits, y, recovery_weight):
    wrong = logits.argmax(1) != y
    importance = np.ones(len(y), dtype=np.float64)
    if wrong.any() and (~wrong).any():
        importance[wrong] = recovery_weight / wrong.mean()
        importance[~wrong] = (1. - recovery_weight) / (~wrong).mean()
    competitors = logits.copy()
    ids = np.arange(len(y))
    competitors[ids, y] = -np.inf
    margins = logits[ids, y] - competitors.max(1)
    return importance, max(float(np.median(np.abs(margins))), 1e-5)


class _HeadFitness:
    """A candidate changes a sparse subset of the columns of the cached logits."""
    def __init__(self, x, y, logits, rows, cols, base, origin, direction, radius, importance, temperature):
        self.y, self.logits, self.base = y, logits, base
        self.origin, self.direction, self.radius = origin, direction, radius
        self.importance, self.temperature = importance, temperature
        self.dimension = len(rows) + 1
        self.rows, self.cols = rows, cols
        self.dense = len(cols) > x.shape[1] + 1
        if self.dense:
            # Many classes may select the same input column. Keep one original
            # feature matrix, never a train_count x selected_weight_count copy.
            self.design = x
        else:
            self.design = np.empty((len(y), len(cols)), dtype=np.float32)
            weights = cols < x.shape[1]
            self.design[:, weights] = x[:, cols[weights]]
            self.design[:, ~weights] = 1.
            self.groups = [(c, np.flatnonzero(rows == c)) for c in np.unique(rows)]

    def values(self, theta):
        return _modified_values(self.base, self.origin, theta, self.direction, self.radius)

    def evaluate(self, theta, indices):
        idx = slice(None) if indices is None else indices
        values = self.values(theta)
        delta = values - self.base
        logits = self.logits[idx].copy()
        design = self.design[idx]
        if self.dense:
            update = np.zeros((logits.shape[1], design.shape[1] + 1), dtype=np.float32)
            update[self.rows, self.cols] = delta
            logits += design @ np.ascontiguousarray(update[:, :-1]).T + update[:, -1]
        else:
            for c, group in self.groups:
                logits[:, c] += np.einsum('ij,j->i', design[:, group], delta[group])
        return _margin_loss(logits, self.y[idx], self.importance[idx], self.temperature)


def _margin_loss(logits, y, importance, temperature):
    ids = np.arange(len(y))
    true_logits = logits[ids, y].copy()
    logits[ids, y] = -np.inf
    margins = (logits.max(1) - true_logits) / temperature
    return float(np.average(np.logaddexp(0., margins), weights=importance))


class _ClassDirectionFitness:
    """Two bounded search coefficients per output plus one global contrast coefficient."""
    def __init__(self, x, y, logits, rows, cols, base, origin, direction, radius, importance, temperature):
        self.y, self.logits, self.base = y, logits, base
        self.importance, self.temperature = importance, temperature
        self.classes, self.group = np.unique(rows, return_inverse=True)
        self.dimension = 2 * len(self.classes) + 1
        self.low, self.high = _bounds(origin, radius)
        room = np.minimum(base.astype(np.float64) - self.low, self.high.astype(np.float64) - base)

        def basis_and_response(vector):
            peaks = np.zeros(len(self.classes))
            np.maximum.at(peaks, self.group, np.abs(vector))
            scale = peaks[self.group]
            unit = np.divide(vector, scale, out=np.zeros_like(room), where=scale > 0)
            basis = room * unit
            matrix = np.zeros((len(self.classes), x.shape[1] + 1), dtype=np.float32)
            matrix[self.group, cols] = basis
            response = x @ np.ascontiguousarray(matrix[:, :-1]).T + matrix[:, -1]
            return basis, response

        # Compute these linear logit responses once per block. Ranking a new SNES
        # sample needs only two scaled vectors per example regardless of head width.
        self.contrast, self.contrast_logits = basis_and_response(direction)
        self.gain, self.gain_logits = basis_and_response(base)

    def coefficients(self, theta):
        count = len(self.classes)
        a = np.tanh(theta[:count] + theta[-1])
        b = np.tanh(theta[count:2 * count])
        bound = np.maximum(1., np.abs(a) + np.abs(b))
        return a / bound, b / bound

    def values(self, theta):
        a, b = self.coefficients(theta)
        result = self.base + self.contrast * a[self.group] + self.gain * b[self.group]
        return np.clip(result.astype(self.base.dtype), self.low, self.high)

    def evaluate(self, theta, indices):
        idx = slice(None) if indices is None else indices
        a, b = self.coefficients(theta)
        logits = self.logits[idx].copy()
        logits[:, self.classes] += (self.contrast_logits[idx] * a.astype(np.float32)
                                    + self.gain_logits[idx] * b.astype(np.float32))
        return _margin_loss(logits, self.y[idx], self.importance[idx], self.temperature)


def validate_config(config=None):
    """Resolve defaults and reject invalid search settings before feature extraction."""
    if config is not None and not isinstance(config, dict):
        raise ValueError('algorithm_config must be a JSON object')
    defaults = dict(top_k=64, population=8, batch_size=1024, sigma=.25, recovery_weight=.35, blocks=1,
                    coordinate_mode='independent', whiten_contrast=False)
    cfg = {**defaults, **(config or {})}
    unknown = cfg.keys() - defaults.keys()
    if unknown:
        raise ValueError(f'Unknown BIRDNN-SNES configuration: {sorted(unknown)}')
    for name, lower in [('top_k', 1), ('population', 4), ('batch_size', 1), ('blocks', 1)]:
        cfg[name] = _integer(cfg[name], name, lower)
    if cfg['coordinate_mode'] not in ('independent', 'class_directions'):
        raise ValueError('coordinate_mode must be independent or class_directions')
    if type(cfg['whiten_contrast']) is not bool:
        raise ValueError('whiten_contrast must be a boolean')
    if cfg['whiten_contrast'] and cfg['coordinate_mode'] != 'class_directions':
        raise ValueError('whiten_contrast requires class_directions coordinates')
    if cfg['population'] % 2:
        raise ValueError('population must be even')
    for name in ('sigma', 'recovery_weight'):
        if isinstance(cfg[name], (bool, np.bool_)) or not isinstance(cfg[name], (float, int, np.number)):
            raise ValueError(f'{name} must be a number')
        cfg[name] = float(cfg[name])
    if not 1e-5 <= cfg['sigma'] <= 2. or not 0 < cfg['recovery_weight'] < 1.:
        raise ValueError('Invalid SNES sigma or recovery_weight')
    return cfg


def optimize_head(train_x, train_y, val_x, val_y, weight, bias, *, allowed_weight=None,
                  allowed_bias=None, radius=.01, max_evaluations=41, seed=0, config=None,
                  objective='score'):
    """Return repaired classifier arrays and JSON metrics. Only training data directs SNES."""
    cfg = validate_config(config)
    seed = _integer(seed, 'seed', 0)
    budget = _integer(max_evaluations, 'max_evaluations', 1)
    if (isinstance(radius, (bool, np.bool_)) or not isinstance(radius, (float, int, np.number))
            or not np.isfinite(radius) or radius <= 0 or objective not in ('score', 'accuracy', 'cross_entropy')):
        raise ValueError('Invalid search radius or validation objective')
    weight, bias = np.asarray(weight), np.asarray(bias)
    if (weight.ndim != 2 or min(weight.shape) == 0 or weight.shape[0] < 2 or bias.shape != (len(weight),)
            or weight.dtype != np.float32 or bias.dtype != np.float32
            or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
        raise ValueError('Expected finite float32 classifier weights and biases')
    classes, features = weight.shape
    x, y = _dataset(train_x, train_y, features, classes)
    vx, vy = _dataset(val_x, val_y, features, classes)
    batch_size = min(len(y), cfg['batch_size'])
    pop = cfg['population']
    allowed = np.column_stack((_mask(allowed_weight, weight.shape), _mask(allowed_bias, bias.shape)))
    if not allowed.any():
        raise ValueError('Selected scope contains no eligible classifier parameters')
    original = np.column_stack((weight, bias))
    logits = x @ weight.T + bias
    val_logits = vx @ weight.T + bias
    if not np.isfinite(logits).all() or not np.isfinite(val_logits).all():
        raise ValueError('Invalid baseline logits')
    base_correct = val_logits.argmax(1) == vy
    baseline = _metrics(val_logits, vy, base_correct)
    importance, temperature = _risk_weights(logits, y, cfg['recovery_weight'])
    start_errors = int((logits.argmax(1) != y).sum())
    gen_cost = pop + 1 + int(batch_size < len(y))
    blocks = max(1, min(cfg['blocks'], budget // (1 + gen_cost)))
    evaluations, validation_checks, best_block, best_generation = 0, 1, 0, 0
    history, block_logs = [], []
    selected = np.zeros_like(allowed)
    current_head = original.copy()
    winner, best = original.copy(), baseline

    def validation_rank(metrics):
        acc, ce = metrics['accuracy'], metrics['cross_entropy']
        return (-ce, acc) if objective == 'cross_entropy' else (acc, -ce)

    whitening = _training_covariance(x) if cfg['whiten_contrast'] else None
    for block in range(blocks):
        # Refresh localization on the current repair-set champion; validation is only a gate for export.
        pred = logits.argmax(1)
        rows, cols, direction = _locate(x, y, pred, allowed, cfg['top_k'], whitening=whitening)
        selected[rows, cols] = True
        coordinate_type = _ClassDirectionFitness if cfg['coordinate_mode'] == 'class_directions' else _HeadFitness
        coords = coordinate_type(x, y, logits, rows, cols, current_head[rows, cols], original[rows, cols],
                                 direction, radius, importance, temperature)
        initial_loss = coords.evaluate(np.zeros(coords.dimension), None)
        remaining_blocks = blocks - block
        generations = (budget - evaluations - remaining_blocks) // (remaining_blocks * gen_cost)
        if not np.any(pred != y):
            generations = 0
        opt = PersistentSNES(coords.dimension, len(y), seed + block,
                             {'population': pop, 'batch_size': batch_size, 'sigma': cfg['sigma']}, initial_loss)
        evaluations += 1
        last_check = 0
        champion = current_head
        for _ in range(generations):
            opt.step(coords)
            evaluations += opt.generation_cost
            record = dict(block=block+1, generation=opt.generation, evaluations=evaluations, repair_loss=opt.best_loss)
            if opt.best_call != last_check:
                champion = current_head.copy()
                champion[rows, cols] = coords.values(opt.best_theta)
                # Materialize the proposed head before validating, including float32 weight rounding.
                val = _metrics(vx @ np.ascontiguousarray(champion[:, :-1]).T + champion[:, -1], vy, base_correct)
                validation_checks += 1
                last_check = opt.best_call
                if validation_rank(val) > validation_rank(best):
                    winner, best = champion, val
                    best_block, best_generation = block+1, opt.generation
                record['validation'] = val
            history.append(record)
        block_logs.append(dict(block=block+1, diagnostic_errors=int((pred != y).sum()),
                               initial_loss=initial_loss, best_loss=opt.best_loss,
                               selected_coordinates=len(rows), search_dimension=coords.dimension, generations=opt.generation))
        if not generations:
            break
        current_head = champion
        if block+1 < blocks:
            logits = x @ np.ascontiguousarray(current_head[:, :-1]).T + current_head[:, -1]
    rows, cols = np.nonzero(selected)
    selection = []
    is_weight = cols < features
    weight_indices = rows[is_weight] * features + cols[is_weight]
    for name, shape, indices in [('classifier.weight', weight.shape, weight_indices),
                                 ('classifier.bias', bias.shape, rows[~is_weight])]:
        if len(indices):
            selection.append({'parameter':name, 'shape':list(shape), 'indices':np.sort(indices).tolist()})
    report = dict(baseline=baseline, best=best, evaluations=evaluations, validation_checks=validation_checks,
                  selection={'format':'heuristics.selection.v1', 'targets':selection}, history=history,
                  repair_examples=len(y), repair_errors=start_errors, initial_repair_loss=block_logs[0]['initial_loss'],
                  last_block_best_repair_loss=block_logs[-1]['best_loss'], selected_coordinates=len(rows),
                  changed_coordinates=int((winner != original).sum()), config={**cfg, 'batch_size':batch_size},
                  blocks=block_logs, best_block=best_block, best_generation=best_generation,
                  reason='no_repair_errors' if not block_logs[-1]['diagnostic_errors'] else 'generation_budget_exhausted')
    return np.ascontiguousarray(winner[:, :-1]), winner[:, -1].copy(), report
