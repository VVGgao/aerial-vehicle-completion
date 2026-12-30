"""Command-line entry points. No network calls or default private data paths."""

import argparse
import json
from pathlib import Path

from .method import METHODS, targets


def write_metrics(folder, report):
    text = json.dumps(report, indent=2, allow_nan=False)
    (folder / "results.json").write_text(text + "\n", encoding="utf8")


def demo(args):
    from .diagram import diagram
    from .synthetic import simulate

    report, masks, target = simulate(args.out)
    write_metrics(args.out, report)
    (args.out / "comparison.svg").write_text(diagram(report, masks, target), encoding="utf8")
    print("Synthetic demonstration only. Positive delta favors Full.")
    print("registration      Base       Full      delta (pp)")
    for name in masks:
        row = report["registration"][name]
        stats = row["scores"]
        print(
            f"{name:14} {stats['raw']['iou_pct']:8.2f}   {stats['full']['iou_pct']:8.2f}   {row['delta_pp']:+9.2f}"
        )


def build(args):
    from .surface import decode, load_pair
    from .synthetic import example_fields

    if args.base:
        axes, a, b = load_pair(args.base, args.full)
        length = args.length
    else:
        axes, a, b, length = example_fields()
    fields, c = targets(a, b, axes[2], length)
    if args.steps:
        import torch

        torch.set_num_threads(min(torch.get_num_threads(), 4))
    method = args.method
    mesh, info = decode(axes, fields[method], args.spacing, args.steps, args.seed, args.device)
    mesh.export(args.out / (method + ".glb"))
    report = {
        "source": "local" if args.base else "synthetic",
        "field_match": c,
        "method": method,
        "length_m": length,
        "requested_spacing_m": args.spacing,
        "surface": info,
    }
    write_metrics(args.out, report)
    print(f"{method}  {info['mode']}  {info['faces']} faces  watertight={info['watertight']}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="vehicle-completion", description=__doc__)
    commands = p.add_subparsers(required=True)
    sample = commands.add_parser("demo", help="Run the synthetic registration comparison")
    sample.add_argument("--out", type=Path, default=Path("outputs/demo"))
    sample.set_defaults(run=demo)
    export = commands.add_parser(
        "build", help="Extract a body from synthetic or user-supplied grids"
    )
    export.add_argument("--out", type=Path, default=Path("outputs/body"))
    export.add_argument("--base", type=Path, help="Base NPZ with x, y, z, sdf")
    export.add_argument("--full", type=Path, help="Full NPZ on the identical grid")
    export.add_argument(
        "--length", type=float, help="Actual body length in metres, excluding grid margin"
    )
    export.add_argument("--method", choices=METHODS, default="taper")
    export.add_argument(
        "--spacing", type=float, default=0.014, help="Requested mesh grid spacing in metres"
    )
    export.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Zero for direct extraction, positive for neural fitting",
    )
    export.add_argument("--seed", type=int, default=313)
    export.add_argument(
        "--device", choices=["cpu", "cuda"], help="Neural path only, CUDA when available"
    )
    export.set_defaults(run=build)
    args = p.parse_args(argv)
    if args.run is build:
        supplied = (args.base is not None, args.full is not None, args.length is not None)
        if any(supplied) and not all(supplied):
            p.error("--base, --full and --length must be provided together")
        if args.steps < 0:
            p.error("--steps cannot be negative")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        p.error("Use a new or empty output directory to protect existing results.")
    args.out.mkdir(exist_ok=True, parents=True)
    try:
        args.run(args)
    except ModuleNotFoundError as e:
        if e.name == "torch":
            p.error("Install PyTorch for neural fitting or choose --steps 0.")
        raise
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))
    print(f"Results in {args.out}")


if __name__ == "__main__":
    main()
