"""Run Frechet-CUDA (StefanMeintrup/Frechet-CUDA) on pairs of path files and print one JSON line per pair."""
import json
import sys
import time

import numpy as np

import frechet_cuda

# its discrete Frechet bound is recursive: the container needs --ulimit stack=-1 for long paths
names = sys.argv[1:]
for pair in zip(names[::2], names[1::2]):
    a, b = (frechet_cuda.Curve(np.loadtxt(name, delimiter=",", dtype=np.float64)) for name in pair)
    begin = time.perf_counter()
    res = frechet_cuda.compute_distance(a, b)
    print(json.dumps({"ms": 1000 * (time.perf_counter() - begin), "iters": res.number_searches, "fd": res.value}))
