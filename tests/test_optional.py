import importlib.util
import unittest

import numpy as np
import trimesh

from vehicle_completion.fusion import soft_hull
from vehicle_completion.geometry import rear_distance


class OptionalTests(unittest.TestCase):
    def test_bilinear_pooling(self):
        axes = [np.arange(-1, 2, dtype=float)] * 3
        p = np.array([[2.0, 0, 2, 6], [0, 2, 2, 6], [0, 0, 1, 3.0]])
        dist = np.ones((5, 5))
        a = soft_hull(axes, [p, p], [dist, dist * 2], quantile=0.5, chunk=4)
        np.testing.assert_allclose(a[1, 1, :], [1.5, 2.25, 3.0])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "optional OpenCV")
    def test_gaussian_field(self):
        from vehicle_completion.fusion import track_field

        rng = np.random.default_rng(7)
        p = rng.normal(size=(14000, 3))
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        p = p * [0.9, 0.65, 2.0] + [0.0, 0.8, 0.0]
        q = np.column_stack([p, np.full(len(p), 0.8), np.full(len(p), 0.05)])
        axes = [
            np.linspace(-1.3, 1.3, 31),
            np.linspace(-0.3, 1.9, 29),
            np.linspace(-2.55, 2.55, 60),
        ]
        sdf = track_field(q, axes, (1.85, 1.6, 4.2))
        self.assertTrue((sdf < 0).any() and (sdf > 0).any())
        np.testing.assert_allclose(sdf, sdf[::-1], atol=1e-5)

    @unittest.skipUnless(importlib.util.find_spec("igl"), "optional libigl")
    def test_geometric_proxy(self):
        mesh = trimesh.creation.box()
        stats = rear_distance(mesh, [[0, 0, 0.55]] * 12)
        self.assertAlmostEqual(stats["median_mm"], 50)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_neural_and_shared_fits(self):
        import torch

        from vehicle_completion.body_fit import evaluate, fit
        from vehicle_completion.prior import fit_prior

        torch.set_num_threads(2)
        axes = [np.linspace(-1, 1, 17, dtype="f")] * 3
        x, y, z = np.meshgrid(*axes, indexing="ij")
        field = np.sqrt(x * x + y * y + z * z) - 0.55
        model, meta = fit(field, axes, 313, steps=3, device="cpu")
        pred = evaluate(model, meta, np.array([[-0.6, 0, 0], [0.6, 0, 0]]))
        self.assertTrue(np.isfinite(pred).all())
        self.assertAlmostEqual(pred[0], pred[1])
        prior, info = fit_prior(
            [field, field], axes, [2, 2, 2], [0], [1], steps=2, device="cpu"
        )
        self.assertEqual(info["selected"], 2)
        prior_grid = prior.predict(axes)
        np.testing.assert_allclose(prior_grid, prior_grid[::-1], atol=1e-6)
        with self.assertRaises(ValueError):
            fit_prior([field, field], axes, [2, 2, 2], [0], [0], steps=1, device="cpu")
