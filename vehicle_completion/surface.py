"""Extract a body from a signed grid by direct interpolation or neural fitting."""

from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.measure import marching_cubes

from .geometry import topology


def lattice_axes(axes, shape):
    """Check the shared (lateral, vertical, longitudinal) coordinate system."""
    axes = tuple(np.asarray(a) for a in axes)
    if len(axes) != 3 or tuple(a.size for a in axes) != shape:
        raise ValueError("Three axes must agree with the 3-D array shape.")
    for axis in axes:
        if axis.ndim != 1 or axis.size < 3 or not np.isfinite(axis).all():
            raise ValueError("Each axis must be a finite vector with at least three samples.")
        step = np.diff(axis.astype(float))
        if np.min(step) <= 0 or not np.allclose(step, step[0], rtol=1e-4, atol=1e-7):
            raise ValueError("Expected strictly increasing, equally spaced coordinates.")
    return axes


def load_pair(base, full):
    """Read two locally prepared x/y/z/sdf arrays. Object arrays are disabled."""

    def read(path):
        with np.load(Path(path), allow_pickle=False) as archive:
            if not {"x", "y", "z", "sdf"} <= set(archive.files):
                raise ValueError("Each archive must contain x, y, z and sdf arrays.")
            field = archive["sdf"]
            if field.dtype.kind != "f" or not np.isfinite(field).all():
                raise ValueError("Expected a finite floating point field.")
            axes = lattice_axes([archive[i] for i in "xyz"], field.shape)
        return axes, field

    axes, a = read(base)
    other, b = read(full)
    if not all(np.array_equal(x, y) for x, y in zip(axes, other)):
        raise ValueError("Both inputs must use exactly the same grid.")
    return axes, a, b


def extract(axes, field, faces=75000):
    """March the zero set and apply the same post-processing to both paths."""
    axes = lattice_axes(axes, field.shape)
    if not np.isfinite(field).all() or not field.min() < 0 < field.max():
        raise ValueError("A finite field spanning both sides of zero is required.")
    if any((np.take(field, [0, -1], axis=j) <= 0).any() for j in range(3)):
        raise ValueError("Surface touches the boundary. Check the grid margin or fit longer.")
    verts, triangles, _, _ = marching_cubes(
        field,
        level=0.0,
        spacing=[np.diff(a)[0] for a in axes],
        allow_degenerate=False,
        gradient_direction="ascent",
    )
    mesh = trimesh.Trimesh(verts + [a[0] for a in axes], triangles, process=False)
    if mesh.volume < 0:
        mesh.invert()
    if mesh.body_count > 1:
        mesh = max(mesh.split(only_watertight=False), key=lambda part: part.area)
    if len(mesh.faces) > faces:
        mesh = mesh.simplify_quadric_decimation(face_count=faces)
    trimesh.smoothing.filter_taubin(mesh, iterations=4)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def decode(axes, field, spacing=0.014, steps=0, seed=313, device=None):
    """Return a body mesh and diagnostics. Zero steps selects trilinear interpolation."""
    axes = lattice_axes(axes, field.shape)
    if not np.isfinite(spacing) or spacing <= 0 or steps < 0:
        raise ValueError("Spacing must be positive and steps nonnegative.")
    counts = [1 + int(np.rint((a[-1] - a[0]) / spacing)) for a in axes]
    if min(counts) < 3 or np.prod(counts, dtype=float) > 64_000_000:
        raise ValueError("Choose spacing that gives >=3 nodes per axis and <=64M total.")
    fine = [np.linspace(a[0], a[-1], n, dtype="f") for a, n in zip(axes, counts)]
    info = {"mode": "neural" if steps else "direct", "steps": steps}
    if steps:
        from .body_fit import evaluate, fit

        model, meta = fit(field, axes, seed, steps=steps, device=device)
        model.eval()
        info.update(seed=seed, monitor_mae=meta["monitor_mae"])
        # Bound peak inference memory by evaluating individual slices.
        yz = np.stack(np.meshgrid(*fine[1:], indexing="ij"), -1).reshape(-1, 2)
        data = np.empty(counts, dtype="f")
        for i, x in enumerate(fine[0]):
            points = np.column_stack([np.full(len(yz), x, dtype="f"), yz])
            data[i] = evaluate(model, meta, points).reshape(counts[1:])
    else:
        coords = [np.linspace(0, len(a) - 1, n, dtype="f") for a, n in zip(axes, counts)]
        data = map_coordinates(
            field, np.meshgrid(*coords, indexing="ij"), order=1, mode="nearest"
        )
    body = extract(fine, gaussian_filter(data, 0.62))
    info.update(faces=len(body.faces), vertices=len(body.vertices), **topology(body))
    return body, info
