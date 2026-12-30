import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
import trimesh

from vehicle_completion.diagram import diagram
from vehicle_completion.evaluation import boundary_distance, project, rasterize
from vehicle_completion.geometry import rear_centers
from vehicle_completion.method import METHODS, downward, targets
from vehicle_completion.registration import UPPER, exchange, overlap_change, solve, support
from vehicle_completion.surface import extract, load_pair
from vehicle_completion.synthetic import example_fields, simulate


class CompletionTests(unittest.TestCase):
    def test_downward(self):
        x = np.array([5, 4, -1, 2, 3]).reshape(1, -1, 1)
        np.testing.assert_array_equal(downward(x).ravel(), [-1, -1, -1, 2, 3])
        np.testing.assert_array_equal(downward(downward(x)), downward(x))

    def test_control_budget(self):
        axes, a, b, length = example_fields()
        fields, c = targets(a, b, axes[2], length)
        self.assertEqual(tuple(fields), METHODS)
        self.assertTrue(0 < c < 1)
        self.assertTrue(np.all(fields["full"] <= fields["raw"] + 1e-6))
        self.assertTrue(
            np.isclose(
                abs(fields["taper"] - a).sum(), abs(fields["matched"] - a).sum(), rtol=1e-5
            )
        )
        self.assertGreaterEqual((fields["volume"] < 0).sum(), (fields["taper"] < 0).sum())

    def test_invalid_fields(self):
        a = np.ones((3, 3, 3))
        z = np.arange(3.0)
        for raw, full in [(a, a), (-a, a), (a, a[:2]), (a, a * np.nan)]:
            with self.assertRaises(ValueError):
                targets(raw, full, z, 2.0)
        with self.assertRaises(ValueError):
            extract([z] * 3, -a)

    def test_input_grids(self):
        with TemporaryDirectory() as d:
            p, q = Path(d) / "a.npz", Path(d) / "b.npz"
            a = np.arange(4, dtype="f")
            np.savez(p, x=a, y=a, z=a, sdf=np.ones((4, 4, 4)))
            np.savez(q, x=a, y=a + 1, z=a, sdf=np.ones((4, 4, 4)))
            self.assertEqual(load_pair(p, p)[1].shape, (4, 4, 4))
            with self.assertRaises(ValueError):
                load_pair(p, q)


class RegistrationTests(unittest.TestCase):
    def test_known_transform(self):
        corners = np.array([[0, 0], [1, 0], [1, 2], [0, 2]], float)
        for directions in (None, UPPER):
            fit = solve(support(corners), support(corners * 22 + [15, 64]), directions)
            np.testing.assert_allclose(fit, [22, 15, 64], atol=1e-6)
        with self.assertRaises(ValueError):
            support([[0, 0], [1, 1], [3, 3]])

    def test_center_exchange(self):
        a, b = np.array([30.0, 16.0, 66.0]), np.array([34.0, 10.0, 72.0])
        origin = np.array([0.5, -0.06])
        for code in range(8):
            actual = exchange(a, b, origin, code)
            self.assertEqual(actual[0], (b if code & 1 else a)[0])
            for i in range(2):
                src = b if code & (2 << i) else a
                self.assertAlmostEqual(
                    (origin * actual[0] + actual[1:])[i], (origin * src[0] + src[1:])[i]
                )
        with self.assertRaises(ValueError):
            exchange(a, b, origin, 8)

    def test_iou_identity(self):
        rng = np.random.default_rng(777)
        for _ in range(30):
            a, b, t = rng.uniform(size=(3, 19, 22)) > 0.5
            fg, penalty, delta = overlap_change(a, b, t)
            ref = 100 * ((b & t).sum() / (b | t).sum() - (a & t).sum() / (a | t).sum())
            self.assertAlmostEqual(fg - penalty, ref)
            self.assertAlmostEqual(delta, ref)
        with self.assertRaises(ValueError):
            overlap_change([0], [0], [0])

    def test_projection(self):
        p = np.column_stack([np.eye(3), np.zeros(3)])
        np.testing.assert_allclose(project([[1, 4, 2]], p), [[0.5, 2.0]])
        with self.assertRaises(ValueError):
            project([[1, 4, 0]], p)

    def test_raster_and_boundary(self):
        uv = np.array([[-1, 1], [4, 1], [4, 3], [-1, 3]])
        mask = rasterize(uv, [[0, 1, 2], [2, 3, 0], [0, 0, 0]], (5, 6))
        expected = np.zeros((5, 6), bool)
        expected[1:4, :5] = True
        np.testing.assert_array_equal(mask, expected)
        self.assertEqual(boundary_distance(mask, mask), 0)

    def test_cell_selection(self):
        xyz = [[0.01, 0.35, -1.8], [0.01, 0.35, -1.9], [0.01, 0.35, -2.0], [0.3, 0.32, -1.5]]
        pts = rear_centers(xyz, [0.5, 0.6, 0.1, 0.55], [2.0, 1.6, 4.5])
        np.testing.assert_array_equal(pts, [[0.01, 0.35, -1.9]])


class EndToEndTests(unittest.TestCase):
    def test_synthetic(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            report, masks, target = simulate(path)
            self.assertEqual(report["source"], "synthetic")
            scores = report["registration"]
            self.assertLess(scores["shared_a"]["delta_pp"], 0)
            self.assertGreater(scores["shared_b"]["delta_pp"], 0)
            for key, idx in [("shared_a", 0), ("shared_b", -1)]:
                for experiment in ("support_path_pp", "swap_pp"):
                    self.assertAlmostEqual(scores[key]["delta_pp"], scores[experiment][idx])
                entry = scores[key]["scores"]
                self.assertEqual(entry["raw"]["transform"], entry["full"]["transform"])
            self.assertEqual(len(scores["support_path_pp"]), 11)
            self.assertEqual(len(scores["swap_pp"]), 8)
            for key in ("raw", "full", "taper"):
                mesh = trimesh.load(path / (key + ".glb"), force="mesh", process=False)
                self.assertTrue(mesh.is_watertight)
                self.assertGreater(mesh.volume, 0.0)
            svg = diagram(report, masks, target)
            self.assertTrue(ElementTree.fromstring(svg).tag.endswith("svg"))
            self.assertNotIn("<image", svg)
