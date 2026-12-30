"""One-way geometric checks against local, aligned Gaussian centers."""

import numpy as np


def rear_centers(points, opacity, extent, threshold=0.30, cutoff=-1.68, cell=0.10):
    """Take the rearmost eligible center per lateral/vertical cell, in metres.

    Points MUST be in the fixed evaluation frame. No alignment to a candidate
    is performed. Thresholds and the rear cutoff refer to the studied car.
    """
    points = np.asarray(points, dtype=float)
    opacity = np.asarray(opacity, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or opacity.shape != (len(points),):
        raise ValueError("Expected N x 3 points and N opacities.")
    w, h, length = extent
    if cell <= 0 or min(extent) <= 0 or not 0 <= threshold <= 1:
        raise ValueError("Check vehicle extent, threshold and cell size.")
    if not np.isfinite(points).all() or not np.all((opacity >= 0) & (opacity <= 1)):
        raise ValueError("Positions must be finite and opacity must lie in [0,1].")
    x, y, z = points.T
    valid = (
        (opacity >= threshold)
        & (abs(x) <= w / 2)
        & (y >= 0.25)
        & (y <= h)
        & (z >= -length / 2)
        & (z <= cutoff)
    )
    subset = points[valid]
    bins = np.floor((subset[:, :2] + [w / 2, 0]) / cell).astype(int)
    order = np.argsort(subset[:, 2], kind="stable")
    _, keep = np.unique(bins[order], axis=0, return_index=True)
    return subset[order[keep]]


def rear_distance(mesh, points, minimum=12):
    """Distances from each retained center to its nearest triangle, in millimetres."""
    import igl

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < max(1, minimum):
        raise ValueError("Insufficient valid rear cells.")
    if not np.isfinite(points).all() or not len(mesh.faces):
        raise ValueError("Invalid points or empty surface.")
    d2, _, _ = igl.point_mesh_squared_distance(
        points,
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
    )
    distances = 1000 * np.sqrt(np.maximum(0.0, d2))
    return {
        "count": len(points),
        "median_mm": float(np.median(distances)),
        "mean_mm": float(distances.mean()),
        "p90_mm": float(np.percentile(distances, 90)),
    }


def topology(mesh):
    """Report boundary and non-manifold edges before any automatic repair."""
    counts = np.bincount(mesh.edges_unique_inverse.reshape(-1))
    return {
        "watertight": bool(mesh.is_watertight),
        "boundary_edges": int((counts == 1).sum()),
        "nonmanifold_edges": int((counts > 2).sum()),
    }
