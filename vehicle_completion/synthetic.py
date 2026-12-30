"""A mathematical toy body for demonstration, independent of any dataset."""

import numpy as np

from .evaluation import Projection, compare, project
from .method import endpoints, targets
from .surface import decode


def example_fields():
    """Construct rounded body and cabin volumes with two synthetic wheel wells."""
    axes = tuple(
        np.linspace(low, high, n, dtype="f")
        for low, high, n in [(-1.25, 1.25, 51), (-0.30, 1.95, 46), (-2.45, 2.45, 99)]
    )
    x, y, z = np.meshgrid(*axes, indexing="ij")
    body = 0.45 * ((x / 0.91) ** 4 + ((y - 0.72) / 0.44) ** 4 + (z / 2.10) ** 6) ** 0.25 - 0.45
    cabin = (
        0.54 * ((x / 0.78) ** 4 + ((y - 1) / 0.62) ** 2 + ((z + 0.20) / 1.46) ** 4) ** 0.25
        - 0.54
    )
    field = np.minimum(body, cabin)
    wheel = np.broadcast_to(np.hypot(abs(z) - 1.32, y - 0.26) - 0.39, field.shape)
    raw, full = endpoints(field, axes[1], 0.14, 0.018 - wheel)
    return axes, raw, full, 4.2


def camera_at(eye, look_at):
    """Return a normalized pinhole camera, with image y pointing down."""

    def unit(vector):
        return vector / np.linalg.norm(vector)

    forward = unit(np.asarray(look_at) - eye)
    right = unit(np.cross(forward, [0.0, 1.0, 0.0]))
    down = np.cross(forward, right)
    rot = np.stack([right, down, forward])
    return np.column_stack([rot, -rot @ eye])


def simulate(out):
    """Compare two endpoints and a taper under fixed, synthetic viewing conditions."""
    axes, a, b, length = example_fields()
    fields, c = targets(a, b, axes[2], length)
    camera = camera_at(np.array([8.0, 1.92, -2.15]), [0, 0.78, 0])
    center = project([[0.0, 0.78, 0.0]], camera)[0]
    views = {}
    summary = {"source": "synthetic", "field_match": c, "grids": {}, "surfaces": {}}
    for key, field in fields.items():
        summary["grids"][key] = {
            "occupied": int((field < 0).sum()),
            "change": float(np.abs(field - a).sum()),
        }
    for key in ("raw", "full", "taper", "half"):
        mesh, stats = decode(axes, fields[key], spacing=0.046)
        views[key] = Projection.from_mesh(mesh, camera)
        summary["surfaces"][key] = stats
        if key != "half":
            mesh.export(out / (key + ".glb"))
    # The observed silhouette is rendered from an intermediate body.
    # Both scored endpoints also serve as illustrative shared anchors.
    target = views.pop("half").mask([575.0, 176.0, 100.0], (202, 352))
    results, masks = compare(views, [views["raw"], views["full"]], target, center)
    summary["registration"] = results
    return summary, masks, target
