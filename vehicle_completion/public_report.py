"""Rebuild the public per-car JSON and the result chart from review outputs."""

import argparse
import html
import json
from pathlib import Path

from .public_stats import PROFILES, audit, check_reference


def bundle(runs, target):
    """The export contains only public IDs, numeric summaries and per-car metrics."""
    obj = {}
    for profile in PROFILES:
        data, summary = audit(runs / profile, profile)
        obj[profile] = {"summary": summary, "data": data}
    # Keep numeric arrays on individual lines so the per-car rows can be diffed.
    import re

    pretty = json.dumps(obj, indent=2, allow_nan=False)
    pretty = re.sub(r"\[\s*[-.\d][-.\de+,\s]*\]", lambda m: "".join(m.group().split()), pretty)
    target.write_text(pretty + "\n", encoding="utf-8", newline="\n")


def figure(reference, dest):
    summaries = [check_reference(reference, p) for p in ("full", "neural")]
    ink, light, grid = "#112E48", "#506880", "#D8E2EA"
    colors = ("#007871", "#B04614")
    rows = [
        ("known", "Known camera"),
        ("hull", "Training hull"),
        ("box", "Box reference"),
        ("refit", "Individual refit"),
        ("upper", "Upper outline"),
        ("up12", "Up 12 px"),
        ("down12", "Down 12 px"),
        ("left12", "Left 12 px"),
        ("right12", "Right 12 px"),
    ]
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="682" viewBox="0 0 1180 682" role="img" aria-labelledby="title desc">',
        '<title id="title">ModelNet40 cars, Full minus Base silhouette IoU</title>',
        '<desc id="desc">Both direct and neural extraction are compared across nine registration rules. Intervals resample 100 held-out CAD models, retaining all eight views for each model.</desc>',
        '<rect width="1180" height="682" fill="white"/>',
        '<g font-family="Arial,Helvetica,sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def label(x, y, s, size=16, c=ink, bold=400, anchor="start"):
        body.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{c}" font-weight="{bold}">{html.escape(s)}</text>'
        )

    def line(x1, y1, x2, y2, c=grid, w=1):
        body.append(
            f'<path d="M{x1:.2f} {y1} L{x2:.2f} {y2}" stroke="{c}" stroke-width="{w}"/>'
        )

    def point(x, y, k):
        if k == 0:
            body.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{colors[0]}"/>')
        else:
            body.append(f'<path d="M{x:.2f} {y - 6} l6 6 -6 6 -6 -6 z" fill="{colors[1]}"/>')

    def sx(v):
        return 240 + (v + 8) * 31

    label(32, 40, "MODELNET40   /   CAR", 15, colors[0], 700)
    label(32, 80, "How image alignment changes the measured gain", 32, ink, 700)
    label(
        32,
        112,
        "Full − Base silhouette IoU in percentage points    ·    100 test cars    ·    8 views per car",
        18,
        light,
    )
    for i, (key, name) in enumerate(rows):
        if key in ("hull", "up12", "down12"):
            body.append(
                f'<rect x="24" y="{166 + 44 * i}" width="1132" height="44" fill="#F0F6F8"/>'
            )
    for tick in range(-8, 13, 4):
        x = sx(tick)
        line(x, 165, x, 562, ink if tick == 0 else grid, 1.6 if tick == 0 else 1)
        label(x, 151, f"{tick:+d}" if tick else "0", 15, light, 500, "middle")
    label(34, 151, "Placement", 16, light, 700)
    for k, title in enumerate(("Direct", "MLP")):
        point(923 + 118 * k, 145, k)
        label(936 + 118 * k, 151, title, 16, colors[k], 700)
    for i, (key, name) in enumerate(rows):
        y = 188 + 44 * i
        label(34, y + 6, name, 17, ink, 700 if key == "hull" else 400)
        for k, s in enumerate(summaries):
            d = s["iou_pct"][key]["full_minus_raw"]
            v = y - 7 + 14 * k
            x0, x1 = sx(d["lo"]), sx(d["hi"])
            line(x0, v, x1, v, colors[k], 2)
            for x in (x0, x1):
                line(x, v - 4, x, v + 4, colors[k], 1.6)
            point(sx(d["mean"]), v, k)
            label(1000 + k * 118, y + 6, f"{d['mean']:+.2f}", 18, colors[k], 700, "end")
    line(24, 563, 1156, 563)
    label(
        34,
        595,
        "Intervals show 95% paired bootstrap estimates over cars. A positive gap favors Full.",
        16,
        light,
    )
    label(
        34,
        624,
        "Shifts move both silhouettes from the training-hull placement. All 3D meshes stay fixed.",
        16,
        light,
    )
    gaps = [s["surface_pct"]["full_minus_raw"]["mean"] for s in summaries]
    label(
        34,
        654,
        f"3D surface distance gap (% of car length)  ·  Direct {gaps[0]:+.3f}  ·  MLP {gaps[1]:+.3f}  ·  Lower is better.",
        16,
        ink,
        700,
    )
    dest.write_text("\n".join(body + ["</g></svg>", ""]), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, help="root containing quick/, full/ and neural/ CSVs")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--svg", type=Path, required=True)
    args = p.parse_args()
    if args.runs:
        if args.reference.exists():
            p.error("Choose a new --reference path when exporting fresh runs.")
        args.reference.parent.mkdir(parents=True, exist_ok=True)
        bundle(args.runs, args.reference)
    args.svg.parent.mkdir(parents=True, exist_ok=True)
    figure(args.reference, args.svg)
    print(f"Wrote {args.svg}")


if __name__ == "__main__":
    main()
