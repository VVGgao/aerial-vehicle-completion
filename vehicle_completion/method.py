"""Standalone target constructor. Inputs must already share a canonical grid.
This demo uses synthetic fields only. The private training targets are excluded.
Axes are [width, height, length]. The sign is negative inside the object.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

METHODS = ("raw", "quarter", "matched", "half", "volume", "threequarter", "full", "taper")


def downward(field):
    """Propagate the smallest field value down each vertical column."""
    return np.minimum.accumulate(field[:, ::-1, :], axis=1)[:, ::-1, :]


def endpoints(field, heights, floor, clearance=None):
    """Apply the same wheel and ground constraints to both endpoints.

    clearance is an optional *lower bound* on the field, positive where
    material must be removed. All spatial units must be metres.
    """
    field = np.asarray(field)
    heights = np.asarray(heights)
    if (
        field.ndim != 3
        or heights.shape != (field.shape[1],)
        or not np.all(np.diff(heights) > 0)
        or not np.isfinite(field).all()
        or not np.isfinite(heights).all()
        or not np.isfinite(floor)
    ):
        raise ValueError("Expected a finite 3-D field and increasing height axis.")
    lower = 0.67 * (floor - heights[None, :, None])
    if clearance is not None:
        if clearance.shape != field.shape or not np.isfinite(clearance).all():
            raise ValueError("The wheel constraint must match the field.")
        lower = np.maximum(lower, clearance)

    def constrain(volume):
        return gaussian_filter(np.maximum(volume, lower), 0.94)

    return constrain(field), constrain(0.07 * field + 0.93 * downward(field))


def targets(raw, full, z, length):
    """Return eight signed grids and the uniform field-matching coefficient.

    Count matching uses the first uniform weight reaching the tapered count.
    Tied voxels can prevent equality on some grids. Always check the counts.
    """
    # raw and full are AFTER identical wheel clearance, ground and smoothing.
    raw, full, z = map(np.asarray, (raw, full, z))
    if raw.ndim != 3 or raw.shape != full.shape or z.shape != (raw.shape[-1],):
        raise ValueError("Endpoints and longitudinal coordinates disagree.")
    if (
        length <= 0
        or not np.isfinite(length)
        or not all(np.isfinite(a).all() for a in (raw, full, z))
    ):
        raise ValueError("Use finite fields, finite coordinates and a positive length.")
    w = np.clip(2 - 4 * np.abs(z[None, None, :]) / length, 0, 1)
    delta = np.abs(full - raw)
    if delta.sum() == 0:
        raise ValueError("The target pair is identical")
    c = float(np.sum(w * delta) / np.sum(delta))
    settings = {
        "raw": 0.0,
        "quarter": 0.25,
        "half": 0.5,
        "threequarter": 0.75,
        "full": 1.0,
        "taper": w,
        "matched": c,
    }
    target = np.count_nonzero(((1 - w) * raw + w * full) < 0)
    if np.any((raw < 0) & (full >= 0)):
        raise ValueError("Expected nested occupancies")
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if np.count_nonzero(((1 - mid) * raw + mid * full) < 0) >= target:
            hi = mid
        else:
            lo = mid
    settings["volume"] = hi
    return {k: ((1 - settings[k]) * raw + settings[k] * full).astype("f") for k in METHODS}, c


if __name__ == "__main__":
    x, y, z = np.mgrid[-1:1:31j, 0:1:31j, -2:2:65j]
    f = np.sqrt((x / 0.7) ** 2 + ((y - 0.6) / 0.4) ** 2 + (z / 2) ** 2) - 1

    def floor(t):
        return np.maximum(t, 0.15 - y)

    a, b = floor(f), floor(0.07 * f + 0.93 * downward(f))
    t, c = targets(a, b, z[0, 0], 4)

    def norm(k):
        return np.abs(t[k] - t["raw"]).sum()

    assert np.isclose(norm("taper"), norm("matched"), rtol=1e-5)
    print("Synthetic check passed. Equal-budget coefficient:", c)
