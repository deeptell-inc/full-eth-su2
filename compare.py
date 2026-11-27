"""Compare two result files (.json or .npz) entry by entry.

Usage: python compare.py reference new [rtol]
Every entry of the reference must be present in the new file; entries only in the new file are ignored.
Arrays agree if max|a - b| <= rtol * max(1e-12, max|a|); everything else must be equal,
except the wall-clock entry "seconds". Exit status 1 on any mismatch.
"""
import json
import sys

import numpy as np


def walk(a, b, rtol, path, bad):
    if isinstance(a, dict):
        if not isinstance(b, dict) or not set(a) <= set(b):   # entries only in the new file are not compared
            bad.append((path, "entries of the reference are missing"))
            return
        for k in a:
            if k == "seconds":   # wall-clock time of the run
                continue
            walk(a[k], b[k], rtol, f"{path}/{k}", bad)
        return
    try:
        x, y = np.asarray(a), np.asarray(b)
        if x.dtype.kind in "USO" or y.dtype.kind in "USO":
            raise TypeError
    except (TypeError, ValueError):   # strings, None, ragged lists
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (u, v) in enumerate(zip(a, b)):
                walk(u, v, rtol, f"{path}[{i}]", bad)
        elif a != b:
            bad.append((path, f"{a!r} != {b!r}"))
        return
    if x.shape != y.shape:
        bad.append((path, f"shape {x.shape} != {y.shape}"))
    elif x.size and not np.array_equal(np.isnan(x), np.isnan(y)):
        bad.append((path, "NaN pattern differs"))
    elif x.size:
        d, scale = np.nanmax(np.abs(x - y), initial=0.0), max(1e-12, np.nanmax(np.abs(x), initial=0.0))
        if d > rtol * scale:
            bad.append((path, f"difference {d:.3g} at scale {scale:.3g}"))


def load(name):
    return json.load(open(name)) if name.endswith(".json") else dict(np.load(name))


if __name__ == "__main__":
    ref, new, rtol = sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e-8
    bad = []
    walk(load(ref), load(new), rtol, "", bad)
    for p, why in bad[:20]:
        print(f"  MISMATCH {p}: {why}")
    print(f"{'FAIL' if bad else 'ok  '} {new}  ({len(bad)} mismatches, rtol {rtol:g})")
    sys.exit(1 if bad else 0)
