import unittest

import numpy as np

from cifar100.heuristics.birdnn_snes import optimize_head


class HeadRepairTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.x = rng.normal(size=(256, 4)).astype('float32')
        self.y = (self.x[:, 2] > 0).astype(int)
        self.w = np.zeros((2, 4), dtype='float32')
        self.b = np.array([.05, 0], dtype='float32')

    def test_permission_budget_reproducibility_and_saved_metrics(self):
        mask = np.zeros_like(self.w, bool)
        mask[1, 2] = True
        kw = dict(radius=.9, max_evaluations=62, allowed_weight=mask,
                  allowed_bias=np.zeros_like(self.b, bool), seed=32,
                  config={'population': 4, 'batch_size': 40, 'top_k': 1})

        def run():
            return optimize_head(self.x[:160], self.y[:160], self.x[160:], self.y[160:], self.w, self.b, **kw)
        w, b, r = run()
        np.testing.assert_array_equal(w[~mask], self.w[~mask])
        np.testing.assert_array_equal(b, self.b)
        self.assertLessEqual(np.abs(w - self.w).astype('float64').max(), .9)
        self.assertGreater(r['best']['accuracy'], r['baseline']['accuracy'])
        self.assertEqual(r['best']['accuracy'], ((self.x[160:] @ w.T + b).argmax(1) == self.y[160:]).mean())
        self.assertEqual(r['selection']['targets'][0]['indices'], [6])
        self.assertLessEqual(r['evaluations'], 62)
        w2, b2, r2 = run()
        np.testing.assert_array_equal(w, w2)
        np.testing.assert_array_equal(b, b2)
        self.assertEqual(r, r2)

    def test_genuine_class_activation_localization(self):
        # Channel 0 is constant. Channel 1 separates errors from correct examples.
        x = np.array([[1, 3], [1, 2], [1, -2], [1, -3]], dtype='float32')
        w = np.array([[0, 1], [0, -1]], dtype='float32')
        y = np.array([0, 1, 0, 1])
        b = np.zeros(2, dtype='float32')
        _, _, r = optimize_head(x, y, x, y, w, b, allowed_bias=np.zeros(2, bool), config={'top_k':1})
        index, = r['selection']['targets'][0]['indices']
        self.assertEqual(index % 2, 1)

    def test_validation_can_keep_start_and_rejects_bad_inputs(self):
        vy = (self.x @ self.w.T + self.b).argmax(1)
        _, _, r = optimize_head(self.x, self.y, self.x, vy, self.w, self.b)
        self.assertEqual(r['best']['accuracy'], 1.)
        with self.assertRaises(ValueError):
            optimize_head(self.x, self.y, self.x, vy, self.w, self.b,
                          allowed_weight=np.zeros_like(self.w, bool), allowed_bias=np.zeros(2, bool))
        with self.assertRaises(ValueError):
            optimize_head(self.x, self.y, self.x, vy, self.w, self.b, config={'bogus':1})

    def test_multiple_blocks_enforce_original_bounds_and_do_not_train_on_validation(self):
        def run(vy):
            return optimize_head(self.x[:160], self.y[:160], self.x[160:], vy, self.w, self.b,
                                 seed=4, radius=.07, max_evaluations=62,
                                 config={'top_k':100, 'blocks':3, 'population':4, 'batch_size':64})
        w, b, first = run(self.y[160:])
        _, _, shuffled = run(1 - self.y[160:])
        self.assertEqual(len(first['blocks']), 3)
        self.assertEqual(first['blocks'], shuffled['blocks'])
        self.assertEqual(first['selection'], shuffled['selection'])
        self.assertLessEqual(np.abs(w.astype('float64') - self.w).max(), .07)
        self.assertLessEqual(np.abs(b.astype('float64') - self.b).max(), .07)
        self.assertEqual(first['evaluations'], 3 + sum(v['generations'] * 6 for v in first['blocks']))
        self.assertLessEqual(first['evaluations'], 62)

    def test_baseline_only_budget_keeps_checkpoint(self):
        w, b, report = optimize_head(self.x, self.y, self.x, self.y, self.w, self.b, max_evaluations=1)
        np.testing.assert_array_equal(w, self.w)
        np.testing.assert_array_equal(b, self.b)
        self.assertEqual(report['evaluations'], 1)
        self.assertEqual(report['validation_checks'], 1)

    def test_class_directions_are_low_dimensional_scoped_and_validation_independent(self):
        rng = np.random.default_rng(91)
        x = rng.normal(size=(300, 32)).astype('float32')
        y = (x[:, 1] > 0).astype(int)
        w = np.zeros((2, 32), dtype='float32')
        allowed = np.ones_like(w, dtype=bool)
        allowed[:, ::2] = False
        def run(vy):
            return optimize_head(x[:200], y[:200], x[200:], vy, w, self.b, allowed_weight=allowed,
                                 seed=7, radius=.08, max_evaluations=81,
                                 config={'coordinate_mode': 'class_directions', 'top_k': 100,
                                         'blocks': 2, 'batch_size': 40, 'population': 4})
        out, b, first = run(y[200:])
        _, _, changed_labels = run(1 - y[200:])
        self.assertEqual(first['blocks'], changed_labels['blocks'])
        self.assertEqual(first['selection'], changed_labels['selection'])
        self.assertEqual(first['blocks'][0]['search_dimension'], 5)
        self.assertLessEqual(first['evaluations'], 81)
        np.testing.assert_array_equal(out[~allowed], w[~allowed])
        self.assertLessEqual(np.abs(out.astype(float) - w).max(), .08)
        self.assertLessEqual(np.abs(b.astype(float) - self.b).max(), .08)
        actual = ((x[200:] @ out.T + b).argmax(1) == y[200:]).mean()
        self.assertEqual(actual, first['best']['accuracy'])
        self.assertGreater(actual, first['baseline']['accuracy'])

    def test_cached_class_directions_match_materialized_logits(self):
        from cifar100.heuristics.birdnn_snes import _ClassDirectionFitness, _margin_loss
        rng = np.random.default_rng(123)
        xs = self.x[:50]
        head = rng.normal(scale=.1, size=(3, 5)).astype(np.float32)
        rows = np.array([0, 0, 1, 2, 2])
        cols = np.array([1, 4, 3, 1, 4])
        y = rng.integers(0, 3, len(xs))
        init = xs @ head[:, :-1].T + head[:, -1]
        base = head[rows, cols]
        fit = _ClassDirectionFitness(xs, y, init, rows, cols, base, base, np.array([1.,0.,-1.,0.,0.]),
                                     .2, np.ones(len(xs)), .5)
        theta = rng.normal(size=fit.dimension)
        head[rows, cols] = fit.values(theta)
        expected = xs @ head[:, :-1].T + head[:, -1]
        ids = np.array([0, 5, 6, 11, 22])
        self.assertAlmostEqual(fit.evaluate(theta, ids),
                               _margin_loss(expected[ids], y[ids], np.ones(len(ids)), .5), places=6)

    def test_whitened_contrast_matches_training_covariance_solve(self):
        from cifar100.heuristics.birdnn_snes import _locate, _training_covariance
        x = np.array([[1., 1.1], [1.2, .9], [-.7, -.8], [-1.3, -1.1]], dtype='float32')
        y = np.array([0, 1, 1, 0]); pred = np.array([0, 0, 1, 1])
        masks = np.ones((2, 3), bool)
        masks[0, 1] = False
        mean, regularized = _training_covariance(x)
        cov = np.cov(x.T, bias=True)
        np.testing.assert_allclose(regularized, cov + .1 * cov.diagonal().mean() * np.eye(2))
        rows, cols, direction = _locate(x, y, pred, masks, 6, whitening=(mean, regularized))
        expected = np.linalg.solve(regularized, (x[3].astype(float) - x[1]) / 2)
        by_coordinate = dict(zip(zip(rows,cols), direction))
        self.assertNotIn((0, 1), by_coordinate)
        self.assertAlmostEqual(by_coordinate[0, 0], expected[0])
        self.assertAlmostEqual(by_coordinate[0, 2], -expected[0] * mean[0])

    def test_whitening_scope_and_one_class_constant_features(self):
        config = {'whiten_contrast':True, 'coordinate_mode':'class_directions', 'population':4}
        x = np.ones((10, 3), dtype=np.float32)
        weight = self.w[:, :3].copy()
        allowed = np.zeros_like(weight, bool); allowed[1, 1] = True
        repaired, _, report = optimize_head(x, np.ones(10,int), self.x[:, :3], self.y, weight, self.b,
                                            allowed_weight=allowed, config=config)
        np.testing.assert_array_equal(repaired[~allowed], weight[~allowed])
        self.assertTrue(np.isfinite(report['best']['cross_entropy']))
        with self.assertRaises(ValueError):
            optimize_head(self.x,self.y,self.x,self.y,self.w,self.b,config={'whiten_contrast':True})
