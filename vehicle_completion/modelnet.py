"""Fetch and verify the car split of the original Princeton ModelNet40 OFF release.

Only fetch ranges needed by ZipFile. A local official ZIP or verified OFF cache
works without networking. Nothing is extracted using an archive-provided path.
"""

import hashlib
import io
import os
import time
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import trimesh

URL = "https://modelnet.cs.princeton.edu/ModelNet40.zip"
SIZE = 2_039_180_837
BLOCK = 8 * 1024**2
MAX_BYTES = 48 * 1024**2
# First nine train and four test members in the original ZIP, in archive order.
SMALL = (61, 148, 23, 39, 124, 15, 103, 166, 32, 289, 294, 209, 200)


def manifest(quick=False):
    entries = {}
    for line in (
        files("vehicle_completion")
        .joinpath("modelnet40.sha256")
        .read_text("ascii")
        .splitlines()
    ):
        digest, name = line.split()
        entries[name] = digest
    ids = SMALL if quick else range(1, 298)
    expected = {f"{'train' if i <= 197 else 'test'}/car_{i:04d}.off" for i in range(1, 298)}
    if set(entries) != expected or len(set(entries.values())) != 297:
        raise ValueError("Incomplete or duplicate ModelNet40 car manifest.")
    return {name: h for name, h in entries.items() if int(name[-8:-4]) in ids}


def check_hash(data, digest, name):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(
            f"SHA-256 mismatch for {name}. Check your OFF release or move the bad file."
        )


class RangeFile(io.RawIOBase):
    """Seekable view of a fixed release. Reject full responses and wrong ranges."""

    def __init__(self):
        super().__init__()
        self.pos = 0
        self._block = lru_cache(maxsize=3)(self._fetch)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = (0, self.pos, SIZE)[whence] + offset
        if pos < 0:
            raise ValueError("Negative offset")
        self.pos = pos
        return pos

    def _fetch(self, index):
        lo = index * BLOCK
        hi = min(SIZE, lo + BLOCK) - 1
        req = Request(URL, headers={"Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity"})
        for attempt in range(3):
            try:
                with urlopen(req, timeout=90) as response:
                    if (
                        response.status != 206
                        or response.getheader("Content-Range") != f"bytes {lo}-{hi}/{SIZE}"
                    ):
                        raise ValueError(
                            "Server did not return the pinned ZIP range. Use --archive."
                        )
                    data = response.read(hi - lo + 2)
                    if len(data) == hi - lo + 1:
                        return data
                    raise OSError("Incomplete response")
            except (OSError, URLError) as exc:
                if attempt == 2:
                    raise OSError(
                        "Could not fetch ModelNet40. Retry or use --archive."
                    ) from exc
                time.sleep(attempt + 1)

    def read(self, size=-1):
        start = self.pos
        end = SIZE if size < 0 else min(SIZE, start + size)
        if start >= end:
            return b""
        if end - start > MAX_BYTES:
            raise ValueError("Unexpectedly large read from remote ZIP")
        pieces = []
        while self.pos < end:
            index, offset = divmod(self.pos, BLOCK)
            take = min(BLOCK - offset, end - self.pos)
            pieces.append(self._block(index)[offset : offset + take])
            self.pos += take
        return b"".join(pieces)


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def prepare(root, quick=False, archive=None, offline=False):
    """Return ordered train/test paths. Verify the cache on every invocation."""
    root = Path(root)
    entries = manifest(quick)
    missing = []
    for name, digest in entries.items():
        path = root / name
        if not path.is_file():
            missing.append(name)
        else:
            if path.stat().st_size > MAX_BYTES:
                raise ValueError(f"Unexpected file size for {name}")
            check_hash(path.read_bytes(), digest, name)
    if missing:
        if offline and archive is None:
            raise FileNotFoundError(
                f"{len(missing)} files missing. Supply --archive or omit --offline."
            )
        print(
            f"Reading {len(missing)} ModelNet40 cars from {'local ZIP' if archive else URL}",
            flush=True,
        )
        with ZipFile(archive if archive is not None else RangeFile()) as z:
            lookup = {name: z.getinfo("ModelNet40/car/" + name) for name in missing}
            for i, name in enumerate(sorted(missing, key=lambda n: lookup[n].header_offset), 1):
                info = lookup[name]
                if not 0 < info.file_size <= MAX_BYTES or info.compress_size > MAX_BYTES:
                    raise ValueError(f"Unexpected member size for {name}")
                data = z.read(info)
                check_hash(data, entries[name], name)
                _write(root / name, data)
                if i % 25 == 0 or i == len(missing):
                    print(f"Verified {i}/{len(missing)} new OFF files", flush=True)
    return tuple(
        [root / n for n in sorted(entries) if n.startswith(s + "/")] for s in ("train", "test")
    )


LENGTH = 4.5  # Canonical units. ModelNet does not supply measured dimensions.


def load_car(path):
    """Read only the triangular OFF format used by the verified car split.

    Source z is vertical. Use the longer horizontal axis as longitudinal,
    without inferring front versus rear. Align the ground and box center.
    """
    raw = Path(path).read_bytes()
    header, counts, text = raw.split(b"\n", 2)
    if header.strip() != b"OFF":
        raise ValueError("Expected an OFF mesh")
    nv, nf, _ = map(int, counts.split())
    a = np.fromstring(text.decode("ascii"), sep=" ")
    if min(nv, nf) < 1 or len(a) != 3 * nv + 4 * nf or not np.isfinite(a).all():
        raise ValueError("Invalid OFF data")
    tri = a[3 * nv :].reshape(-1, 4)
    faces = tri[:, 1:].astype(np.int64)
    if (
        not np.all(tri[:, 0] == 3)
        or not np.array_equal(faces, tri[:, 1:])
        or faces.min() < 0
        or faces.max() >= nv
    ):
        raise ValueError("Invalid triangle indices")
    ids, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    v = a[: 3 * nv].reshape(-1, 3)[ids]
    d = np.ptp(v, axis=0)
    if d.min() <= 0:
        raise ValueError("Degenerate car dimensions")
    # (x,z,-y) or (y,z,x) is a proper rotation.
    xyz = v[:, [1, 2, 0]] if d[0] > d[1] else v[:, [0, 2, 1]] * [1, 1, -1]
    offset = (xyz.max(0) + xyz.min(0)) / 2
    offset[1] = xyz[:, 1].min()
    xyz = (xyz - offset) * (LENGTH / max(d[0], d[1]))
    return trimesh.Trimesh(xyz, inverse.reshape(-1, 3), process=False)
