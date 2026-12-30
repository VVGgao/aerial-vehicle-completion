"""Pairing checks, per-car aggregation and paired bootstrap for the CAD study."""

import csv
import json
from pathlib import Path

import numpy as np

from .modelnet import manifest
from .public_eval import RULES, SHIFTS, TRUE, VIEWS
from .public_shapes import METHODS, SEEDS

PROFILES = {"quick": ("direct",), "full": ("direct",), "neural": tuple(map(str, SEEDS))}
B = 10000
RNG = 2027
COLS = tuple(m + "_iou" for m in METHODS) + ("foreground_pp", "excess_pp")
PARAMS = ("scale", "tx", "ty")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def car_ids(profile, split):
    return [
        Path(name).stem
        for name in sorted(manifest(profile == "quick"))
        if name.startswith(split + "/")
    ]


def _params(row, method):
    p = np.asarray([float(row[method + "_" + k]) for k in PARAMS])
    if p[0] <= 0 or not np.isfinite(p).all():
        raise ValueError("Non-finite or invalid placement")
    return p


def _validate(frame):
    for rule in RULES:
        row = frame[rule]
        z = np.array([float(row[k]) for k in COLS])
        delta = float(row["delta_pp"])
        if (
            not np.isfinite(z).all()
            or np.any(z[:-2] < 0)
            or np.any(z[:-2] > 100)
            or not np.isfinite(delta)
            or abs(z[1] - z[0] - delta) > 1e-8
            or abs(z[-2] - z[-1] - delta) > 1e-8
        ):
            raise ValueError("Invalid IoU or overlap decomposition")
        transforms = [_params(row, m) for m in METHODS]
        if rule not in ("refit", "upper") and not np.array_equal(
            transforms, np.broadcast_to(transforms[0], (len(METHODS), 3))
        ):
            raise ValueError(f"Not a shared placement for {rule}")
        if rule == "known" and not np.array_equal(transforms[0], TRUE):
            raise ValueError("Incorrect calibrated placement")
        if rule in SHIFTS:
            want = _params(frame["hull"], "raw") + [0, *SHIFTS[rule]]
            if not np.allclose(transforms[0], want, atol=1e-9, rtol=0):
                raise ValueError(f"Unexpected transform for {rule}")


def records(folder, profile):
    """Read the actual CSVs. Require every Cartesian-product cell exactly once."""
    ids = car_ids(profile, "test")
    fits = PROFILES[profile]
    scores = np.empty((len(ids), len(fits), len(VIEWS), len(RULES), len(COLS)))
    distances = np.empty((len(ids), len(fits), len(METHODS)))
    shared = {}
    for j, fit in enumerate(fits):
        rows = read_csv(folder / fit / "scores.csv")
        geo = read_csv(folder / fit / "geometry.csv")
        index = {(r["car"], int(r["elevation"]), int(r["azimuth"]), r["rule"]): r for r in rows}
        xyz = {r["car"]: r for r in geo}
        if (
            len(index) != len(rows)
            or len(rows) != len(ids) * len(VIEWS) * len(RULES)
            or set(xyz) != set(ids)
            or len(geo) != len(ids)
        ):
            raise ValueError("Missing, extra or duplicate CAD/view/rule row")
        for i, car in enumerate(ids):
            distances[i, j] = [float(xyz[car][m]) for m in METHODS]
            if not np.isfinite(distances[i, j]).all() or (distances[i, j] < 0).any():
                raise ValueError("Invalid 3D distance")
            for k, (el, az) in enumerate(VIEWS):
                try:
                    frame = {r: index[(car, el, az, r)] for r in RULES}
                except KeyError as e:
                    raise ValueError(f"Unpaired view {e}") from e
                _validate(frame)
                for rule in ("hull", "box"):
                    placement = _params(frame[rule], "raw")
                    first = shared.setdefault((car, el, az, rule), placement)
                    if not np.allclose(first, placement, atol=1e-9, rtol=0):
                        raise ValueError("Shared placement changed across seeds")
                scores[i, j, k] = [[float(frame[r][c]) for c in COLS] for r in RULES]
    # Average over seeds and views WITHIN each car, then give every CAD equal weight.
    return {
        "ids": ids,
        "rules": list(RULES),
        "columns": list(COLS),
        "fits": list(fits),
        "views": [list(x) for x in VIEWS],
        "train_ids": car_ids(profile, "train"),
        "per_car": scores.mean(axis=(1, 2)).round(9).tolist(),
        "surface_pct": distances.mean(axis=1).round(9).tolist(),
    }


def summarize(data, profile):
    ids = car_ids(profile, "test")
    want = (
        ids,
        car_ids(profile, "train"),
        list(RULES),
        list(COLS),
        list(PROFILES[profile]),
        [list(x) for x in VIEWS],
    )
    fields = ("ids", "train_ids", "rules", "columns", "fits", "views")
    if tuple(data[k] for k in fields) != want:
        raise ValueError("Wrong split, view schedule, fits or schema")
    a = np.asarray(data["per_car"], float)
    g = np.asarray(data["surface_pct"], float)
    if (
        a.shape != (len(ids), len(RULES), len(COLS))
        or g.shape != (len(ids), len(METHODS))
        or not np.isfinite(a).all()
        or not np.isfinite(g).all()
        or (g < 0).any()
        or (a[:, :, :-2] < 0).any()
        or (a[:, :, :-2] > 100).any()
        or not np.allclose(
            a[:, :, 1] - a[:, :, 0], a[:, :, -2] - a[:, :, -1], atol=3e-9, rtol=0
        )
    ):
        raise ValueError("Invalid paired records")
    idx = np.random.default_rng(RNG).integers(len(ids), size=(B, len(ids)))

    def pair(x):
        lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
        return {
            "mean": round(float(x.mean()), 7),
            "lo": round(float(lo), 7),
            "hi": round(float(hi), 7),
        }

    def report(x):
        means = {m: round(float(v), 7) for m, v in zip(METHODS, x.mean(0))}
        return {
            **means,
            "full_minus_raw": pair(x[:, 1] - x[:, 0]),
            "taper_minus_raw": pair(x[:, 2] - x[:, 0]),
        }

    by_rule = {rule: report(a[:, k, :-2]) for k, rule in enumerate(RULES)}
    gap = a[:, :, 1] - a[:, :, 0]
    shifts = {
        rule: pair(gap[:, RULES.index(rule)] - gap[:, RULES.index("hull")])
        for rule in ("box", *SHIFTS)
    }
    return {
        "cars": len(ids),
        "observations": len(ids) * len(VIEWS),
        "score_rows": len(ids) * len(VIEWS) * len(RULES) * len(PROFILES[profile]),
        "iou_pct": by_rule,
        "change_in_gap_pp": shifts,
        "surface_pct": report(g),
    }


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def audit(folder, profile):
    data = records(folder, profile)
    summary = summarize(data, profile)
    save_json(folder / "per-car.json", data)
    save_json(folder / "summary.json", summary)
    return data, summary


def print_table(profile, summary):
    print(
        f"{profile}: {summary['cars']} cars / {summary['observations']} views / {summary['score_rows']} rows"
    )
    print("rule       Base   Full  Taper    Full - Base (pp)  [paired 95% CI]")
    for rule, s in summary["iou_pct"].items():
        d = s["full_minus_raw"]
        print(
            f"{rule:9} {s['raw']:6.2f} {s['full']:6.2f} {s['taper']:6.2f}    {d['mean']:+.3f}  [{d['lo']:+.3f}, {d['hi']:+.3f}]"
        )
    d = summary["surface_pct"]["full_minus_raw"]
    print(f"3D Full - Base (% length): {d['mean']:+.4f}  [{d['lo']:+.4f}, {d['hi']:+.4f}]")


def check_reference(reference, profile, actual=None):
    """Check the frozen statistics. For new runs compare every car, not just the mean."""
    entry = json.loads(Path(reference).read_text(encoding="utf-8"))[profile]
    saved = entry["data"]
    expected = summarize(saved, profile)
    if entry["summary"] != expected:
        raise ValueError("Reference summary does not match its per-car rows.")
    if actual is not None:
        summarize(actual, profile)
        # CPU raster rounding and neural optimization can differ across builds.
        tol = (0.30, 0.10) if profile == "neural" else (0.025, 0.005)
        for field, limit in zip(("per_car", "surface_pct"), tol):
            err = float(np.abs(np.array(saved[field]) - np.array(actual[field])).max())
            print(f"{field}: max abs error {err:.7f} (limit {limit})")
            if err > limit:
                raise ValueError(
                    "Reference tolerance exceeded. Check versions and per-car results."
                )
    return expected
