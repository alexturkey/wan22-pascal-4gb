#!/usr/bin/env python3
"""Compare the PNG frames of an output folder with a reference hash list.

The reference list is in `sha256sum` format ("<64 hex>  frame_000.png").
Frames are matched by their number (the digits before ".png"), so a folder that
uses another file prefix still compares correctly.

Exit code 0: every reference frame is present and byte-identical, nothing extra.
Exit code 1: at least one mismatch, missing or extra frame.
Exit code 2: usage error (missing folder or list).

Usage:
    python verify_frames.py <frames_dir> <reference.sha256> [--quiet]
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

NUM = re.compile(r"(\d+)\.png$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_reference(path: Path) -> dict:
    ref = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition(" ")
        name = name.strip().lstrip("*").strip()
        m = NUM.search(name)
        if len(digest) != 64 or not m:
            raise ValueError("bad reference line: %r" % line)
        ref[int(m.group(1))] = digest.lower()
    return ref


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("reference", type=Path)
    ap.add_argument("--quiet", action="store_true", help="print only the summary line")
    a = ap.parse_args(argv)

    if not a.frames_dir.is_dir():
        print("not a folder: %s" % a.frames_dir, file=sys.stderr)
        return 2
    if not a.reference.is_file():
        print("reference list not found: %s" % a.reference, file=sys.stderr)
        return 2
    try:
        ref = read_reference(a.reference)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2

    found = {}
    for p in sorted(a.frames_dir.glob("*.png")):
        m = NUM.search(p.name)
        if m:
            found[int(m.group(1))] = p

    same = diff = 0
    problems = []
    for idx in sorted(ref):
        p = found.get(idx)
        if p is None:
            problems.append("MISSING   frame %d" % idx)
        elif sha256_file(p) == ref[idx]:
            same += 1
        else:
            diff += 1
            problems.append("DIFFERENT frame %d (%s)" % (idx, p.name))
    extra = sorted(set(found) - set(ref))
    for idx in extra:
        problems.append("EXTRA     frame %d (%s)" % (idx, found[idx].name))

    if not a.quiet:
        for line in problems:
            print(line)
    ok = not problems
    print("%s: %d of %d frames byte-identical%s" % (
        "BYTE_IDENTICAL" if ok else "MISMATCH", same, len(ref),
        "" if ok else " (%d different, %d missing, %d extra)" % (
            diff, len(ref) - same - diff, len(extra))))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
