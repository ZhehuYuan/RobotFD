"""RobotFD demo: compare ./fd with an independent CPU reference and with Frechet-CUDA.

Parts (choose with --parts): generated, droid, nclt, speed, scale. SPEED_N and SCALE_N (environment) change lengths.
"generated" needs no data; "droid" needs docker/fetch_droid.py (in the folder droid of --data);
the others need the NCLT ground-truth files (docker/fetch_nclt.sh) in --data.
"""
import argparse
import glob
import itertools
import json
import math
import os
import random
import re
import subprocess  # nosec B404 - only runs the local binaries of this image
import sys
import tempfile
import time

BIN = os.environ.get("ROBOTFD_BIN", "/opt/robotfd")
BASELINE = os.environ.get("BASELINE_DIR", "/opt/baseline")
SESSIONS = ("2012-01-08", "2012-01-15")
TOL = 1e-5  # metres


def write_path(name, points):
    with open(name, "w", encoding="ascii") as out:
        for p in points:
            out.write(",".join(repr(c) for c in p) + "\n")


def run(cmd, timeout=3600):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)  # nosec B603


def robotfd(a, b, dims, oversize=False):
    """Run the command-line tool and parse what it prints."""
    cmd = [os.path.join(BIN, "fd"), a, b, str(dims)] + (["1"] if oversize else [])
    begin = time.time()
    res = run(cmd)
    out = {"wall": time.time() - begin, "code": res.returncode}
    keys = {"lb": "LB", "ub": "UB", "fd": "Result", "iters": "Iteration", "ms": "Total Time", "pre_ms": "Pre Time"}
    for key, label in keys.items():
        found = re.search(rf"^{label}: (\S+)", res.stdout, re.M)
        out[key] = float(found.group(1)) if found else math.nan
    problems = [ln for ln in (res.stdout + res.stderr).splitlines()
                if re.search(r"error|failed|assert", ln, re.I)]
    out["ok"] = res.returncode == 0 and not problems and math.isfinite(out["fd"])
    if not out["ok"]:
        print("    fd return code", res.returncode, problems[:2])
    return out


def reference(a, b, dims):
    return json.loads(run([os.path.join(BIN, "fdref"), a, b, str(dims)]).stdout)


def certify(a, b, dims, radius, tol):
    res = json.loads(run([os.path.join(BIN, "fdref"), a, b, str(dims), repr(radius), repr(tol)]).stdout)
    return res["above"] and not res["below"]


def compare(label, a, b, dims):
    """One line per path pair: fd, fd with forced Memory-Saving mode, and the references."""
    ref = reference(a, b, dims)
    pub, forced = robotfd(a, b, dims), robotfd(a, b, dims, oversize=True)
    print(f"{label} exact FD {ref['fd']:.7f} | fd {pub['fd']:.7f} err {pub['fd'] - ref['fd']:+.2e}"
          f" | fd (Memory-Saving) err {forced['fd'] - ref['fd']:+.2e} | iterations {pub['iters']:.0f}")
    print(f"    UB - DFD {pub['ub'] - ref['dfd']:+.1e} | LB {pub['lb']:.7f}, VE-FD {ref['vefd']:.7f},"
          f" LB - VE-FD {pub['lb'] - ref['vefd']:+.2e},"
          f" LB - (VE-FD without top weights) {pub['lb'] - ref['vefd_notop']:+.1e}", flush=True)
    return {"pub": abs(pub["fd"] - ref["fd"]), "forced": abs(forced["fd"] - ref["fd"]),
            "dfd": abs(pub["ub"] - ref["dfd"]), "vefd": abs(pub["lb"] - ref["vefd"]),
            "notop": abs(pub["lb"] - ref["vefd_notop"])}


def summary(name, rows):
    def good(key):
        return sum(r[key] <= TOL for r in rows)
    print(f"[demo] {name}: within {TOL} m of the reference, of {len(rows)} pairs: fd {good('pub')},"
          f" fd Memory-Saving {good('forced')}, UB = DFD {good('dfd')}, LB = VE-FD {good('vefd')},"
          f" LB = VE-FD without top weights {good('notop')}; worst fd error {max(r['pub'] for r in rows):.4g} m", flush=True)


def part_generated(tmp):
    """Generated curves (ours, not from the paper)."""
    rng = random.Random(1)  # nosec B311 - test data
    rows = []
    for case in range(24):
        dims = 2 + case % 2
        m, n = rng.randint(120, 1500), rng.randint(120, 1500)
        noise = (0.02, 0.2, 1.0)[case % 3]

        def curve(count, offset):
            pts = []
            for k in range(count):
                s = 20.0 * k / (count - 1)
                base = (s, 3 * math.sin(0.7 * s), math.cos(0.4 * s))
                pts.append(tuple(base[d] + offset + rng.gauss(0, noise) for d in range(dims)))
            return pts
        names = [os.path.join(tmp, f"g{i}.txt") for i in (0, 1)]
        write_path(names[0], curve(m, 0.0))
        write_path(names[1], curve(n, 0.3))
        rows.append(compare(f"  generated {case:2d} {dims}D {m:4d}x{n:4d} noise {noise}:", *names, dims))
    summary("generated curves", rows)
    return rows


class Nclt:
    def __init__(self, folder, tmp):
        self.tmp = tmp
        self.paths = []
        for day in SESSIONS:
            pts = []
            with open(os.path.join(folder, f"groundtruth_{day}.csv"), encoding="ascii") as src:
                for line in src:
                    cols = [c.strip() for c in line.split(",")[1:4]]
                    if len(cols) == 3 and "nan" not in line and (not pts or pts[-1] != cols):
                        pts.append(cols)
            self.paths.append(pts)
            print(f"  NCLT {day}: {len(pts)} vertices without nan and consecutive duplicates")

    def files(self, count, dims):
        """Write both sessions resampled uniformly by index to count vertices."""
        names = []
        for day, pts in zip(SESSIONS, self.paths):
            sel = [pts[round(k * (len(pts) - 1) / (count - 1))] for k in range(count)]
            name = os.path.join(self.tmp, f"nclt_{day}_{count}_{dims}.txt")
            if not os.path.exists(name):
                with open(name, "w", encoding="ascii") as out:
                    out.writelines(",".join(p[:dims]) + "\n" for p in sel)
            names.append(name)
        return names


def frechet_cuda(pairs):
    cmd = [sys.executable, os.path.join(BASELINE, "run_baseline.py")] + [name for pair in pairs for name in pair]
    res = run(cmd)
    if res.returncode:
        print(f"  Frechet-CUDA stopped with code {res.returncode}: {res.stderr.strip()[-200:]}")
        return []
    return [json.loads(line) for line in res.stdout.splitlines()]


def part_droid(folder):
    """Table II and III of the paper, with the path lengths of Table I, on the public subset droid_100."""
    sizes = {}
    for name in sorted(glob.glob(os.path.join(folder, "ep_*.txt"))):
        with open(name, encoding="ascii") as src:
            sizes[name] = sum(1 for _ in src)
    rng = random.Random(1)  # nosec B311 - choice of test pairs
    paper = {"DROID100": (2, 99, "15 ms, 8.4 iterations; 7 ms, 11.8 iterations; 0.46x"),
             "DROID1000": (102, 912, "22 ms, 9.9 iterations; 38 ms, 13.8 iterations; 1.7x"),
             "DROID3000": (1000, 2908, "74 ms, 14.3 iterations; 787 ms, 19.1 iterations; 11x")}
    for label, (low, high, values) in paper.items():
        names = [n for n, size in sizes.items() if low <= size <= high]
        pairs = list(itertools.combinations(names, 2))
        pairs = rng.sample(pairs, min(32, len(pairs)))
        robotfd(*pairs[0], 3)  # the first start is slower
        ours = [robotfd(*pair, 3) for pair in pairs]
        base = frechet_cuda([pairs[0]] + pairs)[1:]
        if len(base) != len(ours):
            continue

        def mean(rows, key):
            return sum(r[key] for r in rows) / len(rows)
        worst = max(abs(o["fd"] - b["fd"]) for o, b in zip(ours, base))
        print(f"[demo] {label}: {len(names)} paths, mean length {sum(sizes[n] for n in names) / len(names):.0f},"
              f" {len(pairs)} pairs: fd {mean(ours, 'ms'):.1f} ms, {mean(ours, 'iters'):.1f} iterations; Frechet-CUDA"
              f" {mean(base, 'ms'):.1f} ms, {mean(base, 'iters'):.1f} iterations;"
              f" {mean(base, 'ms') / mean(ours, 'ms'):.2g}x (largest FD difference {worst:.1g} m)")
        print(f"       paper: {values}", flush=True)


def part_nclt(nclt):
    rows = [compare(f"  NCLT {dims}D n={n:5d}:", *nclt.files(n, dims), dims)
            for dims in (3, 2) for n in (1000, 2000, 4000, 8000, 16000)]
    summary("NCLT", rows)
    good = all(r["pub"] <= TOL for r in rows)
    print(f"[demo] P1 (published fd equals the exact FD on NCLT): {'PASS' if good else 'FAIL'}")
    return good


def part_speed(nclt):
    ratio = 0.0
    for n in (int(x) for x in os.environ.get("SPEED_N", "1000 2000 4000 8000").split()):
        a, b = nclt.files(n, 3)
        runs = [robotfd(a, b, 3) for _ in range(3)]
        base = frechet_cuda([(a, b)])
        if not base or abs(base[0]["fd"] - runs[0]["fd"]) > 0.002:  # it rounds its result to 0.001
            print(f"  {n}: no valid result of Frechet-CUDA, not counted: {base}")
            break
        ours = sorted(r["ms"] for r in runs)[1]
        ratio = base[0]["ms"] / ours
        print(f"  NCLT 3D n={n}: fd {ours:.1f} ms (median of 3), {runs[0]['iters']:.0f} iterations;"
              f" Frechet-CUDA {base[0]['ms']:.0f} ms, {base[0]['iters']} iterations; {ratio:.1f}x", flush=True)
    good = ratio >= 10
    print(f"[demo] P2 (at least 10x faster than Frechet-CUDA at the largest length): {ratio:.1f}x"
          f" {'PASS' if good else 'FAIL'}")
    return good


def part_scale(nclt):
    good = True
    for n in (int(x) for x in os.environ.get("SCALE_N", "32000 64000 100000").split()):
        a, b = nclt.files(n, 3)
        res = robotfd(a, b, 3)
        text = "confirmed" if certify(a, b, 3, res["fd"], TOL) else "NOT confirmed"
        print(f"  NCLT 3D n={n}: FD {res['fd']:.7f}, LB {res['lb']:.7f}, UB {res['ub']:.7f}, {res['iters']:.0f} iterations,"
              f" {res['ms'] / 1000:.2f} s, CPU decision at +/-{TOL} m: {text}", flush=True)
        good = good and res["ok"]
    print(f"[demo] P3 (fd finishes on the longest paths): {'PASS' if good else 'FAIL'}")
    return good


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", default="")
    parser.add_argument("--data", default="/data")
    args = parser.parse_args()
    have = all(os.path.exists(os.path.join(args.data, f"groundtruth_{d}.csv")) for d in SESSIONS)
    droid = os.path.join(args.data, "droid")
    parts = args.parts.split(",") if args.parts else (
        ["generated"] + (["droid"] if os.path.isdir(droid) else []) + (["nclt", "speed", "scale"] if have else []))
    with tempfile.TemporaryDirectory() as tmp:
        checks = {}
        if "generated" in parts:
            part_generated(tmp)
        if "droid" in parts:
            part_droid(droid)
        if set(parts) & {"nclt", "speed", "scale"}:
            nclt = Nclt(args.data, tmp)
            for name, func in (("nclt", part_nclt), ("speed", part_speed), ("scale", part_scale)):
                if name in parts:
                    checks[name] = func(nclt)
    if len(checks) == 3:
        print(f"[demo] RESULT: {'PASS' if all(checks.values()) else 'FAIL'} {checks}")
        return 0 if all(checks.values()) else 1
    print("[demo] RESULT: INCOMPLETE (the criterion needs the parts nclt, speed and scale; see docker/fetch_nclt.sh)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
