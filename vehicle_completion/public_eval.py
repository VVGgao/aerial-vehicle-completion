"""Paired mask and 3-D metrics on held-out ModelNet40 cars."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .evaluation import Projection, project, rasterize
from .modelnet import LENGTH, load_car
from .public_shapes import METHODS
from .registration import UPPER, overlap_change, solve, support
from .synthetic import camera_at

VIEWS = tuple((el, az) for el in (15, 45) for az in (0, 45, 90, 135))
FRAME = (448, 512)
TRUE = np.array([340.0, 256.0, 224.0])
SHIFTS = {"up12": (0, -12), "down12": (0, 12), "left12": (-12, 0), "right12": (12, 0)}
RULES = ("known", "hull", "box", "refit", "upper", *SHIFTS)
N_POINTS = 8192


def camera(el, az):
    a, b = np.deg2rad([el, az])
    at = np.array([0.0, 0.75, 0.0])
    eye = at + 10 * np.array([np.cos(a) * np.sin(b), np.sin(a), np.cos(a) * np.cos(b)])
    return camera_at(eye, at)


def points(mesh, seed):
    return trimesh.sample.sample_surface(mesh, N_POINTS, seed=seed)[0]


def surface_distance(a, b):
    """Mean of two directed mean nearest-sample distances in % of length."""
    f = cKDTree(b).query(a)[0].mean()
    r = cKDTree(a).query(b)[0].mean()
    return float(50 * (f + r) / LENGTH)


def shifted(mask, dx, dy):
    """Integer translation. Refuse to introduce a crop or a wrapped pixel."""
    h, w = mask.shape
    if abs(dy) >= h or abs(dx) >= w:
        raise ValueError("Shift exceeds canvas")
    result = np.zeros_like(mask)
    result[max(0, dy) : min(h, h + dy), max(0, dx) : min(w, w + dx)] = mask[
        max(0, -dy) : min(h, h - dy), max(0, -dx) : min(w, w - dx)
    ]
    if result.sum() != mask.sum():
        raise ValueError("Shift would clip the silhouette")
    return result


def _assert_visible(mask):
    if not mask.any() or mask[[0, -1]].any() or mask[:, [0, -1]].any():
        raise ValueError("Empty or clipped silhouette. No views were dropped.")


def view_rows(projs, anchors, target):
    """One observation. Both shared transforms come exclusively from anchors."""
    _assert_visible(target)
    obs = support(np.argwhere(target)[:, ::-1])
    hull, box = (solve(h, obs) for h in anchors)
    fixed = {"known": TRUE, "hull": hull, "box": box}
    hull_masks = {}
    for rule in RULES:
        scores = {}
        masks = {}
        for name in METHODS:
            source = projs[name]
            if rule in SHIFTS:
                dx, dy = SHIFTS[rule]
                params = hull + [0, dx, dy]
                prediction = shifted(hull_masks[name], dx, dy)
            else:
                params = fixed.get(rule)
                if params is None:
                    params = solve(source.outline, obs, UPPER if rule == "upper" else None)
                prediction = source.mask(params, FRAME)
                if rule == "hull":
                    hull_masks[name] = prediction
            _assert_visible(prediction)
            masks[name] = prediction
            scores[name + "_iou"] = float(
                100 * (prediction & target).sum() / (prediction | target).sum()
            )
            for key, x in zip(("scale", "tx", "ty"), params):
                scores[name + "_" + key] = float(x)
        fg, pen, delta = overlap_change(masks["raw"], masks["full"], target)
        yield {
            "rule": rule,
            **scores,
            "foreground_pp": float(fg),
            "excess_pp": float(pen),
            "delta_pp": float(delta),
        }


def _precompute(shapes, anchors):
    screens = {}
    for key in VIEWS:
        cam = camera(*key)
        refs = [Projection.from_mesh(a, cam).outline for a in anchors]
        projected = {name: Projection.from_mesh(shape, cam) for name, shape in shapes.items()}
        screens[key] = cam, refs, projected
    samples = {name: points(shape, 2027) for name, shape in shapes.items()}
    return screens, samples


# Initialize once per process. Large arrays are not passed with every test car.
def _initialize(context):
    global _CONTEXT
    _CONTEXT = context


def _test_one(path):
    screens, samples = _CONTEXT
    car = load_car(path)
    truth = points(car, 10000 + int(path.stem[-4:]))
    spatial = {m: surface_distance(pts, truth) for m, pts in samples.items()}
    rows = []
    for (el, az), (cam, refs, projs) in screens.items():
        uv = project(car.vertices, cam) * TRUE[0] + TRUE[1:]
        target = rasterize(uv, car.faces, FRAME)
        try:
            for item in view_rows(projs, refs, target):
                rows.append({"car": path.stem, "elevation": el, "azimuth": az, **item})
        except ValueError as exc:
            raise ValueError(f"{path.stem} el={el} az={az}: {exc}") from exc
    return rows, {"car": path.stem, **spatial}


def score(paths, shapes, anchors, jobs):
    context = _precompute(shapes, anchors)
    rows, geometry = [], []

    def collect(stream):
        for i, (details, distances) in enumerate(stream, 1):
            rows.extend(details)
            geometry.append(distances)
            if i % 10 == 0 or i == len(paths):
                print(f"Scored {i}/{len(paths)} held-out cars", flush=True)

    if jobs == 1:
        _initialize(context)
        collect(map(_test_one, paths))
    else:
        with ProcessPoolExecutor(
            max_workers=jobs, initializer=_initialize, initargs=(context,)
        ) as pool:
            collect(pool.map(_test_one, paths))
    return rows, geometry
