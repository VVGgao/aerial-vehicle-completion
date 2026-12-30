"""Optional supervision from canonical Gaussian centres and calibrated training masks.

Callers supply their own alignment, train/validation split and foreground masks.
There is no filesystem lookup or implicit network access.
"""

import numpy as np
from scipy.ndimage import (
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    label,
    map_coordinates,
)
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from skimage.measure import marching_cubes

from .evaluation import project
from .surface import lattice_axes

VIEWS = (
    (0, 0),
    (90, 0),
    (0, 90),
    (0, 45),
    (0, -45),
    (90, 45),
    (90, -45),
    (45, 0),
    (-45, 0),
    (30, 30),
    (-30, 30),
    (60, -30),
    (-60, -30),
    (30, -30),
    (-30, -30),
    (60, 30),
    (-60, 30),
)


def largest(mask):
    ids, n = label(mask)
    if n == 0:
        raise ValueError("No foreground component was recovered.")
    return ids == (1 + np.bincount(ids.ravel())[1:].argmax())


def distance_2d(mask):
    import cv2

    a = np.asarray(mask, dtype=bool).astype("uint8")
    if not a.any() or a.all():
        raise ValueError("A usable mask has a foreground and a background.")
    return cv2.distanceTransform(1 - a, cv2.DIST_L2, 5) - cv2.distanceTransform(
        a, cv2.DIST_L2, 5
    )


def canonical(field, axes, extent):
    """Resample the occupied box into a fixed width/height/length frame."""
    shape = tuple(map(len, axes))
    if field.shape != shape or not (field < 0).any() or min(extent) <= 0:
        raise ValueError("Check field, axes and target extent.")
    center = (0.0, extent[1] * 0.5, 0.0)
    index = []
    for a, q, m, b in zip(axes, np.where(field < 0), center, extent):
        lo, hi = a[q.min()], a[q.max()]
        step = a[1] - a[0]
        index.append(((a - m) * (hi - lo + step) / b + (lo + hi) * 0.5 - a[0]) / step)
    return map_coordinates(
        field, np.meshgrid(*index, indexing="ij"), order=1, cval=0.35
    ).astype("f")


def projection_basis(azimuth, elevation):
    az, el = np.deg2rad([azimuth, elevation])
    d = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    r = np.array([np.cos(az), 0.0, -np.sin(az)])
    return np.stack([r, np.cross(d, r)], 1).astype("f")


def density(relative, weights, basis):
    import cv2

    xy = np.rint(relative @ basis * 44 + 148).astype(int)
    ok = np.abs(xy - 148).max(1) < 148
    counts = np.bincount(xy[ok, 0] + 296 * xy[ok, 1], weights=weights[ok], minlength=296**2)
    smoothed = cv2.GaussianBlur(counts.astype("f").reshape(296, 296), (0, 0), 2.6)
    positive = smoothed[smoothed > 0.00001]
    if not len(positive):
        raise ValueError("Projected density is empty.")
    mask = smoothed > 0.145 * np.percentile(positive, 84)
    closed = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((9, 9), "uint8"))
    return distance_2d(binary_fill_holes(largest(closed))) / 44


def track_field(gaussians, axes, extent):
    """Construct a coarse field from aligned rows (x,y,z,opacity,max_sigma).

    Coordinates and sigma are in metres. Use actual opacity and scale, not logits.
    """
    axes = lattice_axes(axes, tuple(map(len, axes)))
    if not np.allclose(axes[0], -axes[0][::-1], atol=1e-6):
        raise ValueError("The lateral axis must be symmetric around zero.")
    q = np.asarray(gaussians)
    if q.ndim != 2 or q.shape[1] != 5 or not np.isfinite(q).all():
        raise ValueError("Expected finite N x 5 rows.")
    extent = np.asarray(extent, dtype=float)
    center = np.array([0, extent[1] * 0.5, 0])
    ok = (q[:, 3] > 0.028) & (q[:, 4] < 0.235) & (abs(q[:, :3] - center) < extent * 0.60).all(1)
    if not ok.any() or (q[:, 4] <= 0).any() or (q[:, 3] > 1).any() or (q[:, 3] < 0).any():
        raise ValueError("Check the supplied Gaussian opacities and scales.")
    points = q[ok, :3]
    weights = q[ok, 3] ** 0.6 * np.minimum(1.0, 0.09 / np.maximum(0.01, q[ok, 4]))
    relative = (np.concatenate([points, points * [-1, 1, 1]]) - center).astype("f")
    coords = (np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3) - center).astype(
        "f"
    )
    best = np.full(len(coords), -0.6, dtype="f")
    second = best.copy()
    aligned = best.copy()
    for k, view in enumerate(VIEWS):
        b = projection_basis(*view)
        uv = np.rint(coords @ b * 44 + 148).astype(int)
        if uv.min() < 0 or uv.max() >= 296:
            raise ValueError("The grid exceeds the support of the density maps.")
        sd = density(relative, np.tile(weights, 2), b)[uv[:, 1], uv[:, 0]]
        if k < 3:
            np.maximum(aligned, sd, out=aligned)
        np.maximum(second, np.minimum(best, sd), out=second)
        np.maximum(best, sd, out=best)
    raw = np.maximum(0.45 * best + 0.55 * second, aligned - 0.009).reshape(
        tuple(map(len, axes))
    )
    u = gaussian_filter(raw, 1)
    interior = largest(0.5 * (u + u[::-1]) < 0)
    spacing = [a[1] - a[0] for a in axes]
    signed = distance_transform_edt(~interior, sampling=spacing) - distance_transform_edt(
        interior, sampling=spacing
    )
    return canonical(gaussian_filter(signed.astype("f"), 1), axes, extent)


def soft_hull(axes, cameras, distances, quantile=0.978, chunk=8192):
    """CPU implementation of bilinear mask projection and quantile pooling."""
    p = np.asarray(cameras, dtype=float)
    if p.shape != (len(distances), 3, 4) or not len(distances) or not 0 <= quantile <= 1:
        raise ValueError("Supply a 3 x 4 camera for each signed mask.")
    if np.any(p[:, 2, 3] <= 0):
        raise ValueError("Camera origins must map to positive depth.")
    norm = np.linalg.norm(
        p[:, :2, :3] - p[:, :2, 3:] / p[:, 2:, 3:] * p[:, 2:, :3], axis=-1
    ).mean(1)
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError("Invalid camera scale.")
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    values = []
    for start in range(0, len(coords), chunk):
        xyz = coords[start : start + chunk]
        samples = []
        for matrix, mask, scale in zip(p, distances, norm):
            uv = project(xyz, matrix)
            depth = xyz @ matrix[2, :3] + matrix[2, 3]
            sd = map_coordinates(mask, uv[:, ::-1].T, order=1, mode="nearest")
            samples.append(sd * depth / scale)
        values.append(np.quantile(samples, quantile, axis=0))
    return np.concatenate(values).astype("f").reshape(tuple(map(len, axes)))


def refine(prior, axes, extent, cameras, masks, iterations=4):
    """Fuse training silhouettes with a fixed prior using reflected observations."""
    axes = lattice_axes(axes, prior.shape)
    if len(axes[0]) % 2 == 0 or not np.allclose(axes[0], -axes[0][::-1], atol=1e-6):
        raise ValueError("Symmetric grid with a sample on the midplane required.")
    half = (axes[0][len(axes[0]) // 2 :], *axes[1:])
    distances = [distance_2d(m) for m in masks]
    poses = np.asarray(cameras, dtype=float).copy()
    if not len(masks) or poses.shape != (len(masks), 3, 4):
        raise ValueError("Provide a calibrated camera for each training mask.")
    angles = np.arange(68) * np.pi / 34
    theta = np.stack([np.cos(angles), np.sin(angles)])

    def outline(uv):
        uv = np.asarray(uv, dtype="f")
        return (uv[ConvexHull(uv).vertices] @ theta).max(0)

    obs = [outline(np.argwhere(m)[:, ::-1]) for m in masks]
    for i in range(iterations + 1):
        cams = [p * [sign, 1, 1, 1] for p in poses for sign in (1, -1)]
        maps = [d for d in distances for _ in range(2)]
        f = soft_hull(half, cams, maps, 0.982 if i else 0.978)
        f = gaussian_filter(f, 1.0 if i else 1.25)
        mix = canonical(0.17 * prior + 0.83 * np.concatenate([f[:0:-1], f]), axes, extent)
        if i == iterations:
            return mix, poses
        verts = marching_cubes(mix, 0, step_size=2)[0] * [a[1] - a[0] for a in axes] + [
            a[0] for a in axes
        ]
        for p, target in zip(poses, obs):
            matrix = np.column_stack([outline(project(verts, p)), theta.T])

            def residual(z, matrix=matrix, target=target):
                return np.r_[matrix @ z - target, (z[0] - 1) * 185]

            fit = least_squares(residual, [1.0, 0.0, 0.0], loss="soft_l1", f_scale=5.0)
            if not fit.success or fit.x[0] <= 0:
                raise ValueError("Failed to refine a training crop.")
            p[:2] = p[:2] * fit.x[0] + fit.x[1:, None] * p[2]
    raise ValueError("Iterations must be nonnegative.")
