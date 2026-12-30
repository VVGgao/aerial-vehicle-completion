"""Run the self-contained public review protocol. See README.md for examples."""

import argparse
import platform
import time
from importlib import metadata
from pathlib import Path

from . import __version__
from .modelnet import prepare
from .public_eval import score
from .public_shapes import anchors, candidates, train
from .public_stats import PROFILES, audit, check_reference, print_table, save_json, write_csv


def environment():
    libs = {}
    for package in (
        "numpy",
        "scipy",
        "scikit-image",
        "trimesh",
        "fast-simplification",
        "torch",
        "libigl",
        "opencv-python-headless",
        "setuptools",
    ):
        try:
            libs[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            libs[package] = None
    return {
        "avc": __version__,
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "packages": libs,
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser(
        "doctor", help="print interpreter and package versions without reading any data"
    )
    for action, help_text in [
        ("run", "prepare the public data, generate surfaces and evaluate"),
        ("fetch", "download or import and verify only the specified split"),
        ("audit", "recompute statistics and check pairing from an existing run folder"),
        ("check", "recompute the summary in a local reference file"),
    ]:
        cmd = sub.add_parser(action, help=help_text)
        cmd.add_argument("--profile", choices=PROFILES, default="quick")
        if action in ("run", "fetch"):
            cmd.add_argument(
                "--data",
                type=Path,
                default=Path.home() / ".cache" / "avc" / "modelnet40-car",
                help="cache root with train/ and test/ subfolders",
            )
            cmd.add_argument("--archive", type=Path, help="local original ModelNet40.zip")
            cmd.add_argument(
                "--offline", action="store_true", help="never issue a network request"
            )
        if action in ("run", "audit"):
            cmd.add_argument(
                "--out", type=Path, help="results directory (default outputs/<profile>)"
            )
            cmd.add_argument(
                "--verify", type=Path, help="compare per-car values with a local reference file"
            )
        if action == "run":
            cmd.add_argument(
                "--jobs", type=int, default=2, help="worker count, use 1 on small machines"
            )
        if action == "check":
            cmd.add_argument("--reference", type=Path, required=True)
    return p


def run(args):
    start = time.perf_counter()
    profile = args.profile
    out = args.out if args.out is not None else Path("outputs") / profile
    if args.action == "run":
        if args.jobs < 1:
            raise ValueError("--jobs must be positive")
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError(
                "Use an empty --out folder or use audit to recheck existing results."
            )
        if profile == "neural" and environment()["packages"]["torch"] is None:
            raise RuntimeError("Install the CPU build of PyTorch as shown in README.md first.")
        training, test = prepare(args.data, profile == "quick", args.archive, args.offline)
        out.mkdir(parents=True, exist_ok=True)
        save_json(out / "environment.json", environment())
        ref, grids, match = train(training, args.jobs)
        refs = anchors(ref)
        for fit in PROFILES[profile]:
            dst = out / fit
            dst.mkdir()
            seed = None if fit == "direct" else int(fit)
            meshes, details = candidates(grids, dst, seed=seed, jobs=args.jobs)
            save_json(dst / "meshes.json", {"match_coefficient": match, "meshes": details})
            rows, geometry = score(test, meshes, refs, args.jobs)
            write_csv(dst / "scores.csv", rows)
            write_csv(dst / "geometry.csv", geometry)
            print(f"Finished {fit}, elapsed {time.perf_counter() - start:.1f}s", flush=True)
    data, summary = audit(out, profile)
    print_table(profile, summary)
    if args.verify:
        check_reference(args.verify, profile, data)
        print("PASS: paired rows and per-car reference tolerances")
    print(f"Results: {out} ({time.perf_counter() - start:.1f}s)")


def main(argv=None):
    args = parser().parse_args(argv)
    if args.action == "doctor":
        import json

        print(json.dumps(environment(), indent=2))
    elif args.action == "check":
        print_table(args.profile, check_reference(args.reference, args.profile))
        print("PASS: stored per-car data reproduce the summary (no mesh regeneration)")
    elif args.action == "fetch":
        a, b = prepare(args.data, args.profile == "quick", args.archive, args.offline)
        print(f"Verified {len(a)} train and {len(b)} test cars in {args.data}")
    else:
        run(args)


if __name__ == "__main__":
    main()
