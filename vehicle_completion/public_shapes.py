"""Category prototypes from training CAD silhouettes only (ModelNet40 protocol)."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt

from .evaluation import rasterize
from .method import endpoints, targets
from .modelnet import LENGTH, load_car
from .surface import decode

PITCH = 0.05
AXES = tuple(np.arange(lo, hi + 1) * PITCH for lo, hi in [(-32, 32), (-8, 46), (-52, 52)])
PLANES = ((0, 1), (0, 2), (1, 2))
METHODS = ("raw", "full", "taper", "quarter", "half", "threequarter", "matched", "volume")
SEEDS = (313, 314, 315)
FIT_STEPS = 3800


def mapped(fn, inputs, jobs):
    if jobs == 1:
        yield from map(fn, inputs)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            yield from pool.map(fn, inputs)


def training_projection(path):
    """Three integer-center orthographic masks, in lateral/up/longitudinal axes."""
    mesh = load_car(path)
    grid = (mesh.vertices - [axis[0] for axis in AXES]) / PITCH
    return tuple(
        rasterize(grid[:, [b, a]], mesh.faces, (len(AXES[a]), len(AXES[b]))) for a, b in PLANES
    )


def build_fields(votes):
    """Symmetrize the votes before majority thresholding. No heading labels."""
    masks = []
    for k, (a, b) in enumerate(PLANES):
        vote = np.mean([v[k] for v in votes], axis=0)
        for dim, axis in enumerate((a, b)):
            if axis != 1:
                vote = 0.5 * (vote + np.flip(vote, dim))
        masks.append(vote >= 0.5)
    xy, xz, yz = masks
    hull = xy[:, :, None] & xz[:, None, :] & yz[None, :, :]
    if not hull.any():
        raise ValueError("Training visual hull is empty")
    # Suppress lower observations as an explicit corruption, not an aerial sensor model.
    reference = PITCH * (distance_transform_edt(~hull) - distance_transform_edt(hull))
    partial = np.maximum(reference, 0.30 - AXES[1][None, :, None])
    raw, full = endpoints(partial, AXES[1], 0.05)
    grids, c = targets(raw, full, AXES[2], LENGTH)
    return reference, grids, c


def train(paths, jobs):
    print(f"Building a common visual hull from {len(paths)} training CADs", flush=True)
    votes = []
    for i, planes in enumerate(mapped(training_projection, paths, jobs), 1):
        votes.append(planes)
        if i % 50 == 0:
            print(f"Projected {i}/{len(paths)} training cars", flush=True)
    return build_fields(votes)


def anchors(reference):
    hull, _ = decode(AXES, reference, spacing=PITCH)
    box = trimesh.creation.box(extents=[1.90, 1.50, LENGTH])
    box.apply_translation([0, 0.75, 0])
    return hull, box


def _extract(task):
    name, grid, seed = task
    if seed is not None:
        import torch

        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
    shape, info = decode(
        AXES,
        grid,
        spacing=PITCH,
        steps=0 if seed is None else FIT_STEPS,
        seed=seed,
        device="cpu",
    )
    return name, shape, info


def candidates(grids, out, seed=None, jobs=1):
    """Shared optimizer, seed and mesh settings across conditions."""
    shapes, records = {}, {}
    tasks = [(name, grids[name], seed) for name in METHODS]
    for name, shape, info in mapped(_extract, tasks, 1 if seed is None else jobs):
        print(
            f"Extracted {name} ({'direct' if seed is None else f'MLP seed {seed}'})", flush=True
        )
        shapes[name] = shape
        records[name] = {**info, "negative_grid_nodes": int(np.count_nonzero(grids[name] < 0))}
        shape.export(out / f"{name}.glb")
    return shapes, records
