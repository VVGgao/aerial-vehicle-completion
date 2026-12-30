"""Vector comparison of predictions and the synthetic observation."""

import numpy as np
from skimage.measure import approximate_polygon, find_contours


def outline(mask):
    paths = []
    for loop in find_contours(np.pad(mask.astype(float), 1), 0.5):
        points = approximate_polygon(loop - 1, tolerance=0.65)
        paths.append("M" + " L".join(f"{x:.1f},{y:.1f}" for y, x in points) + " Z")
    return " ".join(paths)


def diagram(summary, masks, target):
    if summary.get("source") != "synthetic":
        raise ValueError("This illustration is reserved for the synthetic demo.")
    results = summary["registration"]
    ink = "#162d40"
    blue = "#265d8c"
    orange = "#c6531d"
    grey = "#dce6ef"
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="588" viewBox="0 0 1040 588" role="img" aria-labelledby="title desc">',
        '<title id="title">Synthetic vehicle registration sensitivity</title>',
        '<desc id="desc">Rows use the same two meshes and target. Changing the shared anchor reverses the silhouette ranking in this toy case.</desc>',
        '<rect width="1040" height="588" fill="#ffffff"/>',
        f'<g font-family="Arial, Helvetica, sans-serif" fill="{ink}">',
    ]

    def label(x, y, txt, size=17, weight=400, color=ink, align="start"):
        lines.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" font-size="{size}" font-weight="{weight}">{txt}</text>'
        )

    label(26, 33, "SYNTHETIC DEMO   /   FIXED MESHES AND TARGET", 14, 700, blue)
    label(26, 71, "Changing the reference can reverse the IoU ranking", 27, 700)
    for x, txt in [(26, "Shared fit"), (335, "Base"), (666, "Full"), (942, "Full − Base")]:
        label(x, 121, txt, 17, 700, ink, "middle" if x != 26 else "start")
    for row, (key, heading, model) in enumerate(
        [("shared_a", "Anchor A", "Base"), ("shared_b", "Anchor B", "Full")]
    ):
        y = 138 + 193 * row
        lines.append(f'<path d="M26 {y}H1014" stroke="#ccd8e0"/>')
        label(26, y + 83, heading, 19, 700)
        label(26, y + 109, f"Fit to {model}", 15, 400, "#465e72")
        for cx, method in [(335, "raw"), (666, "full")]:
            pred = masks[key][method]
            lines.append(f'<g transform="translate({cx - 132} {y + 5}) scale(.75)">')
            for mask, color in [(target, blue), (pred, orange), (target & pred, grey)]:
                lines.append(f'<path d="{outline(mask)}" fill="{color}" fill-rule="evenodd"/>')
            lines.append(
                f'<path d="{outline(target)}" fill="none" stroke="{ink}" stroke-width="1.2"/>'
            )
            lines.append("</g>")
            label(
                cx,
                y + 174,
                f"{results[key]['scores'][method]['iou_pct']:.2f}%",
                18,
                700,
                ink,
                "middle",
            )
        delta = results[key]["delta_pp"]
        label(942, y + 84, f"{delta:+.2f} pp", 21, 700, blue if delta < 0 else orange, "middle")
        label(
            942,
            y + 112,
            ("Base leads" if delta < 0 else "Full leads" if delta > 0 else "Tie"),
            15,
            400,
            ink,
            "middle",
        )
    lines.append('<path d="M26 524H1014" stroke="#ccd8e0"/>')
    for x, color, text in [
        (26, grey, "Overlap"),
        (174, blue, "Missed target"),
        (363, orange, "Excess"),
    ]:
        lines.append(f'<rect x="{x}" y="547" width="17" height="17" rx="2" fill="{color}"/>')
        label(x + 25, 561, text, 15)
    label(
        1014,
        561,
        "pp = percentage points    /    simulated data only",
        15,
        400,
        "#465e72",
        "end",
    )
    lines.extend(["</g>", "</svg>"])
    return "\n".join(lines) + "\n"
