"""Perspective silhouettes for controlled registration comparisons.

Camera matrices map 3-D world vertices to camera rays. Scale and crop translation
are fitted later, holding the rays, triangles and target mask fixed.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from .registration import DIRECTIONS, LOWER, UPPER, exchange, overlap_change, solve, support


def project(vertices, camera):
    """Project to normalized camera coordinates with positive depth."""
    xyz = np.asarray(vertices, dtype=float)
    p = np.asarray(camera, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or p.shape != (3, 4):
        raise ValueError("Use N x 3 vertices and a 3 x 4 camera matrix.")
    rays = xyz @ p[:, :3].T + p[:, 3]
    if not np.isfinite(rays).all() or np.any(rays[:, 2] <= 0):
        raise ValueError("All vertices must lie in front of the camera.")
    return rays[:, :2] / rays[:, 2, None]


def rasterize(uv, faces, shape):
    """Rasterize the union of triangles at integer pixel centers.

    Depth ordering is irrelevant for a binary mask with all vertices in front.
    Compute triangle barycentrics in bounded batches, including edge pixels.
    """
    h, w = shape
    if h < 1 or w < 1:
        raise ValueError("Empty viewport")
    out = np.zeros((h, w), dtype=bool)
    tri = np.asarray(uv, dtype=float)[np.asarray(faces)]
    if tri.ndim != 3 or tri.shape[1:] != (3, 2) or not np.isfinite(tri).all():
        raise ValueError("Expected finite projected triangles.")
    lo = np.maximum(0, np.ceil(tri.min(axis=1))).astype(np.int64)
    hi = np.minimum([w - 1, h - 1], np.floor(tri.max(axis=1))).astype(np.int64)
    a, b, c = tri.transpose(1, 0, 2)
    u = a - c
    v = b - c
    det = u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1]
    good = (np.abs(det) >= 1e-8) & np.all(hi >= lo, axis=1)
    ids = np.flatnonzero(good)
    widths = hi[:, 0] - lo[:, 0] + 1
    sizes = widths[ids] * (hi[ids, 1] - lo[ids, 1] + 1)
    # A typical vehicle triangle covers only a few pixels.
    stop = np.cumsum(sizes)
    i = 0
    while i < len(ids):
        start = stop[i] - sizes[i]
        j = max(i + 1, int(np.searchsorted(stop, start + 200_000, side="right")))
        face = np.repeat(ids[i:j], sizes[i:j])
        ix = np.arange(len(face)) - np.repeat(stop[i:j] - sizes[i:j] - start, sizes[i:j])
        x = lo[face, 0] + ix % widths[face]
        y = lo[face, 1] + ix // widths[face]
        dx = x - c[face, 0]
        dy = y - c[face, 1]
        s = (dx * v[face, 1] - dy * v[face, 0]) / det[face]
        t = (dy * u[face, 0] - dx * u[face, 1]) / det[face]
        keep = (s >= -1e-5) & (t >= -1e-5) & (1 - s - t >= -1e-5)
        out[y[keep], x[keep]] = True
        i = j
    return out


@dataclass
class Projection:
    uv: np.ndarray
    faces: np.ndarray
    outline: np.ndarray

    @classmethod
    def from_mesh(cls, mesh, camera):
        uv = project(mesh.vertices, camera)
        return cls(uv, np.asarray(mesh.faces), support(uv))

    def mask(self, params, shape):
        s, x, y = params
        if not np.isfinite(params).all() or s <= 0:
            raise ValueError("Scale must be positive and the placement finite.")
        return rasterize(self.uv * s + [x, y], self.faces, shape)


def boundary_distance(predicted, observed):
    """Symmetric mean boundary distance using exact Euclidean distances, in pixels."""

    def edge(mask):
        return mask & ~binary_erosion(mask, structure=np.ones((3, 3)), border_value=1)

    a, b = edge(predicted), edge(observed)
    if not a.any() or not b.any():
        raise ValueError("Each mask needs a visible boundary.")
    return float(
        0.5 * (distance_transform_edt(~a)[b].mean() + distance_transform_edt(~b)[a].mean())
    )


def score(view, placement, observed, target_support):
    pred = view.mask(placement, observed.shape)
    error = (view.outline * placement[0] + placement[1:] @ DIRECTIONS - target_support)[LOWER]
    stats = {
        "iou_pct": float(100 * (pred & observed).sum() / (pred | observed).sum()),
        "boundary_px": boundary_distance(pred, observed),
        "lower_mae_px": float(np.abs(error).mean()),
        "lower_bias_px": float(error.mean()),
        "clipped": bool(pred[[0, -1], :].any() or pred[:, [0, -1]].any()),
        "transform": placement.tolist(),
    }
    return pred, stats


def compare(views, anchors, observed, center, diagnostics=True):
    """Evaluate two fixed shared references, per-mesh refit and upper-only fit.

    views maps method names (including raw and full) to Projection objects.
    anchors contains two independent projected references in a fixed order.
    center is the normalized 2-D projection of the canonical box center.
    """
    observed = np.asarray(observed, dtype=bool)
    if observed.ndim != 2 or len(anchors) != 2 or not {"raw", "full"} <= set(views):
        raise ValueError("Provide a 2-D mask, exactly two anchors, raw and full.")
    obs = support(np.argwhere(observed)[:, ::-1])
    a, b = [x.outline for x in anchors]
    p, q = solve(a, obs), solve(b, obs)
    results = {}
    masks = {}
    for key, fixed in [("shared_a", p), ("shared_b", q), ("refit", None), ("upper", None)]:
        group = {}
        rendered = {}
        for method, view in views.items():
            params = (
                fixed
                if fixed is not None
                else solve(view.outline, obs, UPPER if key == "upper" else None)
            )
            rendered[method], group[method] = score(view, params, observed, obs)
        fg, penalty, delta = overlap_change(rendered["raw"], rendered["full"], observed)
        results[key] = {
            "scores": group,
            "foreground_pp": float(fg),
            "excess_pp": float(penalty),
            "delta_pp": float(delta),
        }
        masks[key] = rendered
    if diagnostics:

        def delta(placement):
            m = [views[k].mask(placement, observed.shape) for k in ("raw", "full")]
            return float(overlap_change(m[0], m[1], observed)[2])

        results["support_path_pp"] = [
            delta(solve((1 - t) * a + t * b, obs)) for t in np.linspace(0, 1, 11)
        ]
        results["swap_pp"] = [delta(exchange(p, q, np.asarray(center), i)) for i in range(8)]
    return results, masks
