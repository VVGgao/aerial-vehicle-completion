"""Standalone crop registration and IoU analysis from Sections 4.1-4.3.

The caller supplies undistorted perspective-divided vertices and a Boolean mask.
No test images, mesh coordinates, model weights or camera poses are distributed.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError

ANGLES = np.arange(60) * (np.pi / 30)
DIRECTIONS = np.stack([np.cos(ANGLES), np.sin(ANGLES)])
UPPER = np.r_[0, 30:60]  # Image y increases downwards.
LOWER = np.arange(1, 30)


def support(points):
    """Maximal dot products of the convex outline. Points are two-column (x,y)."""
    points = np.unique(np.asarray(points, dtype=np.float32), axis=0)
    if (
        points.ndim != 2
        or points.shape[0] < 3
        or points.shape[1] != 2
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected a non-degenerate two-dimensional shape.")
    try:
        hull = ConvexHull(points)
    except QhullError as error:
        raise ValueError("The outline must enclose nonzero area.") from error
    return (points[hull.vertices] @ DIRECTIONS).max(axis=0)


def solve(anchor_support, observed_support, directions=None):
    """Fit effective scale and translation using soft-L1 at seven pixels."""
    idx = slice(None) if directions is None else directions
    matrix = np.column_stack([anchor_support, DIRECTIONS.T])[idx]
    y = np.asarray(observed_support)[idx]
    start = np.linalg.lstsq(matrix, y, rcond=None)[0]
    fit = least_squares(lambda x: matrix @ x - y, start, loss="soft_l1", f_scale=7.0)
    if not fit.success or fit.x[0] <= 0:
        raise ValueError("Invalid scale or unsuccessful fit")
    return fit.x


def fit_mask(verts, mask, upper=False):
    h_mask = support(np.argwhere(mask)[:, ::-1])
    return solve(support(verts), h_mask, UPPER if upper else None)


def exchange(median, design, origin, condition):
    """Bits 1, 2 and 4 select scale, center x and center y from Design.
    origin is the projected canonical box center in normalized coordinates.
    """
    if not isinstance(condition, (int, np.integer)) or not 0 <= condition <= 7:
        raise ValueError("Use an integer between 0 and 7")

    def centered(params):
        return np.r_[params[0], params[1:] + params[0] * origin]

    mask = np.array([bool(condition & j) for j in (1, 2, 4)])
    x = np.where(mask, centered(design), centered(median))
    return np.r_[x[0], x[1:] - origin * x[0]]


def overlap_change(base, full, target):
    """Return foreground change, excess penalty and difference in points."""

    def counts(pred):
        return (pred & target).sum(), (pred & ~target).sum(), (pred | target).sum()

    base, full, target = (np.asarray(x, dtype=bool) for x in [base, full, target])
    if not base.shape == full.shape == target.shape:
        raise ValueError("Masks must have the same shape.")
    i0, o0, u0 = counts(base)
    i1, o1, u1 = counts(full)
    if not min(u0, u1):
        raise ValueError("Empty union")
    fg = 100 * (i1 - i0) / u1
    penalty = 100 * (i0 / u0) * (o1 - o0) / u1
    delta = 100 * (i1 / u1 - i0 / u0)
    assert abs(fg - penalty - delta) < 1e-9
    return fg, penalty, delta


def self_check():
    # Synthetic rectangles exercise the equations without any measured data.
    a = np.array([[0, 0], [1, 0], [1, 2], [0, 2]], float)
    b = a * 30 + [65, 51]
    for directions in [None, UPPER]:
        assert np.allclose(solve(support(a), support(b), directions), [30, 65, 51])
    x = np.array([30.0, 16.0, 66.0])
    y = np.array([34.0, 10.0, 72.0])
    center = np.array([0.5, -0.06])
    for j in range(8):
        t = exchange(x, y, center, j)
        assert t[0] == (y[0] if j & 1 else x[0])
        for i in range(2):
            src = y if j & (2 << i) else x
            assert np.isclose((center * t[0] + t[1:])[i], (center * src[0] + src[1:])[i])
    a = np.arange(24)
    overlap_change(a < 14, (a >= 3) & (a < 22), a < 18)
    print("Synthetic registration and overlap checks passed.")


if __name__ == "__main__":
    self_check()
