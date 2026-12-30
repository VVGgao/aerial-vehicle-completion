"""Offline tests for the public study. Only tiny generated test fixtures."""

import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from vehicle_completion import modelnet as mn
from vehicle_completion.public_eval import RULES, SHIFTS, TRUE, VIEWS, shifted, surface_distance
from vehicle_completion.public_shapes import METHODS
from vehicle_completion.public_stats import (
    COLS,
    PROFILES,
    _validate,
    car_ids,
    check_reference,
    records,
    summarize,
    write_csv,
)
from vehicle_completion.review import main

TETRA = b"OFF\n4 4 0\n0 0 0\n3 0 0\n0 1 0\n0 0 2\n3 0 1 2\n3 2 1 3\n3 3 1 0\n3 3 0 2\n"


class PublicDataTests(unittest.TestCase):
    def test_official_partition(self):
        self.assertEqual(
            (len(car_ids("full", "train")), len(car_ids("full", "test"))), (197, 100)
        )
        self.assertFalse(set(car_ids("full", "train")) & set(car_ids("full", "test")))
        self.assertEqual(len(mn.manifest(True)), 13)
        self.assertLess(mn.manifest(True).items(), mn.manifest().items())
        self.assertEqual(car_ids("neural", "test"), car_ids("full", "test"))

    def test_off_canonicalization(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "toy.off"
            path.write_bytes(TETRA)
            mesh = mn.load_car(path)
            np.testing.assert_allclose(mesh.extents, [1.5, 3, 4.5])
            np.testing.assert_allclose(mesh.bounds[0], [-0.75, 0, -2.25])
            path.write_bytes(TETRA.replace(b"3 0 1 2", b"3 0 1 8"))
            with self.assertRaises(ValueError):
                mn.load_car(path)

    def test_range_io_and_unrequested_full_response(self):
        raw = b"0123456789"

        class Reply(io.BytesIO):
            status = 206

            def getheader(self, key):
                return self.span

        def response(req, timeout):
            lo, hi = map(int, req.get_header("Range").split("=")[1].split("-"))
            r = Reply(raw[lo : hi + 1])
            r.span = f"bytes {lo}-{hi}/{len(raw)}"
            return r

        with (
            patch.object(mn, "SIZE", len(raw)),
            patch.object(mn, "BLOCK", 4),
            patch.object(mn, "urlopen", side_effect=response),
        ):
            f = mn.RangeFile()
            f.seek(2)
            self.assertEqual(f.read(5), b"23456")
            f.seek(-3, 2)
            self.assertEqual(f.read(), b"789")
            self.assertEqual(f.read(), b"")
            Reply.status = 200
            with self.assertRaises(ValueError):
                mn.RangeFile().read(1)

    def test_offline_archive_allowlist_and_tampered_cache(self):
        digest = hashlib.sha256(TETRA).hexdigest()
        with (
            TemporaryDirectory() as d,
            patch.object(mn, "manifest", return_value={"train/car_0001.off": digest}),
            patch.object(mn, "urlopen", side_effect=AssertionError("unexpected network")),
        ):
            root = Path(d) / "cache"
            with self.assertRaises(FileNotFoundError):
                mn.prepare(root, offline=True)
            archive = Path(d) / "local.zip"
            with ZipFile(archive, "w") as z:
                z.writestr("ModelNet40/car/train/car_0001.off", TETRA)
                z.writestr("../rogue.py", b"untrusted")
            with redirect_stdout(io.StringIO()):
                train, test = mn.prepare(root, archive=archive, offline=True)
            self.assertEqual(test, [])
            self.assertEqual(train[0].read_bytes(), TETRA)
            self.assertFalse((Path(d) / "rogue.py").exists())
            self.assertEqual(mn.prepare(root, offline=True), (train, test))
            train[0].write_bytes(TETRA + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                mn.prepare(root, offline=True)

    def test_no_overwrite(self):
        with TemporaryDirectory() as d:
            marker = Path(d) / "user.txt"
            marker.write_text("keep")
            with self.assertRaisesRegex(ValueError, "empty"):
                main(["run", "--out", d, "--offline"])
            self.assertEqual(marker.read_text(), "keep")


def fake_frame(gap=1.0):
    rows = {}
    for rule in RULES:
        row = {"rule": rule, "foreground_pp": gap, "excess_pp": 0.0, "delta_pp": gap}
        for method in METHODS:
            row[method + "_iou"] = 60.0 + (gap if method == "full" else 0)
            params = TRUE + [0, *SHIFTS.get(rule, (0, 0))]
            row.update({method + "_" + k: v for k, v in zip(("scale", "tx", "ty"), params)})
        rows[rule] = row
    return rows


class PublicMetricsTests(unittest.TestCase):
    def test_integer_shifts_do_not_wrap(self):
        a = np.zeros((6, 7), bool)
        a[3, 2] = True
        self.assertTrue(shifted(a, -2, 1)[4, 0])
        self.assertTrue(shifted(a, 3, -3)[0, 5])
        with self.assertRaises(ValueError):
            shifted(a, -3, 0)

    def test_symmetry_and_units_of_surface_distance(self):
        a = np.array([[0.0, 0.0, 0.0]])
        b = a + [mn.LENGTH * 0.02, 0, 0]
        self.assertAlmostEqual(surface_distance(a, b), 2)
        self.assertAlmostEqual(surface_distance(a, b), surface_distance(b, a))
        self.assertEqual(surface_distance(a, a), 0)

    def test_guard_shared_and_decomposition(self):
        frame = fake_frame()
        _validate(frame)
        frame["box"]["full_tx"] += 1
        with self.assertRaisesRegex(ValueError, "shared"):
            _validate(frame)
        frame = fake_frame()
        frame["hull"]["foreground_pp"] += 1
        with self.assertRaisesRegex(ValueError, "decomposition"):
            _validate(frame)

    def test_exact_pairing_and_car_bootstrap(self):
        with TemporaryDirectory() as d:
            dst = Path(d) / "direct"
            dst.mkdir()
            rows, geo = [], []
            for i, car in enumerate(car_ids("quick", "test")):
                for el, az in VIEWS:
                    for row in fake_frame(float(i)).values():
                        rows.append({"car": car, "elevation": el, "azimuth": az, **row})
                geo.append({"car": car, **dict.fromkeys(METHODS, 2.0)})
            write_csv(dst / "scores.csv", rows)
            write_csv(dst / "geometry.csv", geo)
            data = records(dst.parent, "quick")
            summary = summarize(data, "quick")
            pair = summary["iou_pct"]["known"]["full_minus_raw"]
            self.assertEqual(pair, {"mean": 1.5, "lo": 0.5, "hi": 2.5})
            self.assertEqual(summary["score_rows"], 288)
            self.assertEqual(data["columns"], list(COLS))
            ref = dst / "reference.json"
            ref.write_text(json.dumps({"quick": {"data": data, "summary": summary}}))
            with redirect_stdout(io.StringIO()):
                check_reference(ref, "quick", data)
                data["per_car"][0][0][2] += 0.5
                with self.assertRaisesRegex(ValueError, "tolerance"):
                    check_reference(ref, "quick", data)
            rows[-1] = rows[0]
            write_csv(dst / "scores.csv", rows)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                records(dst.parent, "quick")

    def test_expected_observations_by_profile(self):
        counts = {"quick": (32, 288), "full": (800, 7200), "neural": (800, 21600)}
        for name, fits in PROFILES.items():
            views = len(car_ids(name, "test")) * len(VIEWS)
            self.assertEqual((views, views * len(RULES) * len(fits)), counts[name])

    def test_bad_observation_order_rejected(self):
        data = {
            "ids": car_ids("quick", "test")[::-1],
            "train_ids": car_ids("quick", "train"),
            "rules": list(RULES),
            "columns": list(COLS),
            "fits": list(PROFILES["quick"]),
            "views": [list(v) for v in VIEWS],
        }
        with self.assertRaisesRegex(ValueError, "Wrong split"):
            summarize(data, "quick")

    def test_misplaced_fixed_camera_rejected(self):
        frame = fake_frame()
        for method in METHODS:
            frame["known"][method + "_ty"] += 1
        with self.assertRaisesRegex(ValueError, "calibrated"):
            _validate(frame)

    def test_unexpected_translation_rejected(self):
        frame = fake_frame()
        for method in METHODS:
            frame["down12"][method + "_ty"] -= 1
        with self.assertRaisesRegex(ValueError, "Unexpected transform"):
            _validate(frame)
