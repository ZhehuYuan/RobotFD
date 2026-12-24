---
venue: IROS
year: 2026
repo: ZhehuYuan__RobotFD
url: https://github.com/ZhehuYuan/RobotFD
commit: 3ac52d3
paper: "RobotFD: GPU-Accelerated Fréchet Distance for Robot Path Analysis"
languages: C++, CUDA
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/fetch_nclt.sh, docker/fetch_droid.py, docker/demo/ (fdref.cpp, run_demo.py, run_baseline.py)
base_image: ubuntu:22.04 (CUDA 12.3 compiler from NVIDIA's apt repository)
gpu_required: "yes"
data: "downloaded, public, no account: ground-truth paths of two NCLT sessions (250 MB) and the end-effector paths of droid_100, 100 episodes of DROID (2 GB, 3 MB kept); generated curves (ours) as an extra check"
demo: compares fd with an independent exact Fréchet distance on the CPU, repeats three rows of Table II on public DROID paths against Frechet-CUDA, and runs fd on NCLT paths of up to 100 000 vertices
run_command: docker build -t osrr/zhehuyuan__robotfd:demo . && docker/fetch_nclt.sh <data> && python3 docker/fetch_droid.py <data>/droid && docker run --rm --gpus all --ulimit stack=-1 -v <data>:/data:ro osrr/zhehuyuan__robotfd:demo
result: partial
result_detail: "Unmodified fd equals an independent exact Fréchet distance on 10 of 10 NCLT pairs (worst error 7e-8 m) and 24 of 24 generated pairs; on public DROID paths and the same GPU model as the paper, fd takes 19 ms and Frechet-CUDA 32 ms per pair, 1.7x (Table II, DROID1000: 22 ms, 38 ms, 1.7x); 52x to 61x faster on NCLT resampled to 8000 vertices; 100 000 vertices in 287 s; own criterion PASS; partial because only three of the eight rows of Table II were compared, two of them with few paths, and the full NCLT paths were run only with three changes of ours (236 s)"
fixes: "authors' CUDA paths in the Makefile overridden by CPATH and LIBRARY_PATH; no upstream file changed; Frechet-CUDA built with the stop precision of the paper; tests outside the image: one line that fills the unset array of the VE-FD kernel, and two more changes for long paths (size test in long, thread count limited to what the kernel allows)"
image_size: 159 MB
build_minutes: 2
work_minutes: 150
date: "2026-12-23"
---

## Summary

`fd` computes the continuous Fréchet distance (FD) of two paths on a GPU: discrete FD as upper bound, vertex-edge FD (VE-FD) as lower bound, then bisection with a GPU decision kernel. The unmodified program builds at once and its results are right: they agree with an independent CPU computation in all 34 test pairs. On public DROID paths, with the GPU model of the paper, the time and the speedup of the row DROID1000 of Table II are reproduced.

We also found a way to make it faster. The VE-FD kernel reads an array that is never filled, and with CUDA 12.3 half of the weights drop out. The bound stays valid but is loose (196 m instead of 235 m on NCLT). With one added line, VE-FD equals its reference to 1e-12 m. On NCLT no bisection step is left and `fd` is 20 times faster at 8000 vertices; on DROID it is 2 times faster; on some other curves there is no gain. For more than about 46 000 vertices two more small changes are needed.

The result is `partial`: three of the eight rows of Table II were compared, on a public subset and not on the authors' pairs.

## Repository

- `src/intersection_algorithm_in_parallel.cu` (all kernels), `src/frechet.cpp` (bisection), `src/main.cpp` (command line). No CPU method, no data, no tests, no licence. One branch, no issues.
- The README has the use of the program and the correctness proof of the VE-FD recurrence.
- The baseline of the paper ("Fréchet-GPU", reference 14, Meintrup et al.) is the official implementation, [Frechet-CUDA](https://github.com/StefanMeintrup/Frechet-CUDA). The file and class names of RobotFD follow it.
- **Paper**: DOI 10.1109/IROS61738.2026.11776716; a public copy is on the page of one of the authors (https://xiaodongzhang1911.github.io/Zhang-papers/TR-26-6.pdf). In the first part of this work we had only the abstract, because we had not found this copy. The paper uses an RTX 3090, NCLT, Oxford RobotCar, UZH-FPV and DROID, double precision, and stops both programs at the float epsilon.

## Steps

### Pass criterion (written 2026-12-23, before the first build and the first run; not changed afterwards)

*Note: this text is from the time when we knew only the abstract. The paper, found later, confirms the baseline and the use of NCLT.*

Only the abstract is public: "speedup of up to 39x over the best existing GPU implementation", "extremely long paths (approximately one million vertices) practically tractable".
Data: ground-truth paths (x, y, z) of two NCLT sessions, 2012-01-08 and 2012-01-15 (the paper cites NCLT; which of its paths were used is not public), resampled uniformly by index to n vertices.

- P1 correctness: the FD printed by the unmodified `fd` equals an independent exact continuous Fréchet distance (own CPU decision procedure + bisection) within 1e-5 m for every NCLT length n = 1000, 2000, 4000, 8000, 16000, in 3D and in 2D.
- P2 speed: total time of `fd` at least 10 times lower than that of Frechet-CUDA (Meintrup et al., cited by the paper as [14], the probable baseline) at the largest NCLT length that Frechet-CUDA can handle here (paper: up to 39x).
- P3 scale: `fd` finishes without an error on NCLT paths of 100 000 vertices each.
- PASS = P1, P2 and P3. Reported but not part of the criterion: DFD and VE-FD against their own references, generated curves (ours), forced "oversize" mode, the full paths (0.8 and 1.0 million vertices).

### What was done

Containers ran with two CPUs, one at a time, on a shared host (load 10 to 20) with an RTX 3090. Names such as `run3_nclt.log` are our own log files. `fd_fixed` is a separate binary with our three changes of steps 4, 6 and 7; it was used for tests and is not in the image.

1. **Reference** (`docker/demo/fdref.cpp`), written from the definitions: discrete FD, VE-FD (README recurrence) and exact continuous FD (free-space decision and bisection to 1e-9 m). Checked by hand on two small cases; in one of them VE-FD is 0 and FD is 1, so the three quantities are kept apart. Its FD also agrees with the CPU mode of Frechet-CUDA (precision 0.001 m) for 1000 to 4000 vertices.
2. **Build** at the first attempt (`build1.log`). The Makefile points to `/home/yuan.645/local/cuda`; `CPATH` and `LIBRARY_PATH` replace it without an edit.
3. **Generated curves** (ours; `run1_generated.log`): FD right in 24 of 24, but the printed `LB` (VE-FD) too low in 17 of 24.
4. **Cause.** In the kernel `VEFD`, top-edge part, `double d[dims];` is declared and then read as the segment direction; nothing writes it. The right-edge part computes the direction inline. A reference variant without the top weights gives the printed `LB` in 24 of 24 generated and 10 of 10 NCLT pairs (`run2_generated.log`, `run3_nclt.log`). Reading an unset array is undefined, so another compiler may do something else, including a bound that is too high; we saw only the case above.
   **This line alone** (`d[i] = pa2[i] - pa1[i]`, nothing else changed; `claim1_one_line_warm.log`, `claim1_vefd_reference.log`): VE-FD equals its reference in 13 of 13 pairs and FD stays right. Times below. Writing `pa2[i] - pa1[i]` directly, without the array, gives the same time and needs the same number of registers.
5. **P1** (`run3_nclt.log`), **P2** (`run4_speed.log`, `run5_speed.log`), **P3** (`run6_scale.log`). For P2 we first stopped at 8000 vertices, then added 16 000, because the criterion asks for the largest length. These runs used the default precision of Frechet-CUDA, 0.001. At 24 000 Frechet-CUDA was stopped by us after two minutes: it would have taken over 20 minutes and 18 GB of the shared GPU. The default demo goes to 8000.
6. **Second finding.** `curve1_size * curve2_size > 10000` is an `int` product. At 64 000 x 64 000 it is negative and VE-FD is skipped: `LB` is only the end-point distance, 131.49 m. The same holds for the full NCLT pair (829 306 x 987 774). The result stays right, with more steps. For two paths of equal length the bound is skipped from 46 341 to 65 536 vertices, from 80 265 to 92 681, and so on; tested at 46 340 (bound used) and 46 341 (skipped) (`claim2_overflow_and_threads.log`). The paper says that the test is meant for short paths (m x n < 10000). The allocation size of the interval arrays is an `int` product too; it could only overflow with more than 64 GB of GPU memory, so we did not test it.
7. **Thread limit.** With the missing line, the 3D kernel needs 72 registers, and an RTX 3090 then allows 896 threads per block instead of 1024. The program asks for (shorter length)/82, so the launch fails above about 73 000 vertices: at 100 000, `VEFD launch error: too many resources requested for launch`. The program goes on with `LB: -3` and still gives the right FD after 31 steps, so the line alone brings nothing there (`run6_scale.log`, `claim2_overflow_and_threads.log`). At 70 000 the line alone works. `fd_fixed` limits the thread count to what `cudaFuncGetAttributes` allows (`run7_scale_fixed.log`, `run8_final_gen_nclt.log`).
8. **Full paths** (`run9_full_fixed.log`), `fd_fixed` only: 236 s. The unmodified `fd` was not run on them; from its time per step at 100 000 vertices and about 30 steps we expect about six hours. The paper reports 3331 s on average for its NCLT pairs (mean length 713 000), which are other pairs.
9. **Function call** (`run11_leak.log`, `claim3_leak.log`, unmodified code): `free_memory()` frees the four interval arrays only if `oversize` is set, which is when they do not exist. The class has no destructor and nothing else frees them. Repeated calls of `compute_distance_parallel` lost 0.98 GB of GPU memory each with 4000 vertices and 3.9 GB each with 8000; the seventh call with 8000 changed to the Memory-Saving mode. With the test inverted, the free memory stays constant over seven calls. The command line is not affected.
10. **Comparison with the paper** (later, with the paper at hand). The end-effector positions of droid_100 (the public sample of DROID, 100 episodes) were grouped by the lengths of Table I, and up to 32 random pairs were taken per group. Frechet-CUDA was built with the float epsilon, as in the paper.
11. **Final image**, default command (`branch_default_demo.log`): `RESULT: PASS`.

## Result

**Table II and III of the paper** (mean per pair; the paper has 32 pairs per row from the complete data set, ours come from droid_100):

| Row | | `fd` | Frechet-CUDA | Speedup | Steps `fd` / Frechet-CUDA |
| --- | --- | --- | --- | --- | --- |
| DROID100 (7 paths, 21 pairs) | here | 12.2 ms | 5.0 ms | 0.41x | 13.0 / 13.0 |
| | paper | 15 ms | 7 ms | 0.46x | 8.4 / 11.8 |
| DROID1000 (85 paths, 32 pairs) | here | 19.1 ms | 32.2 ms | 1.7x | 12.4 / 14.5 |
| | paper | 22 ms | 38 ms | 1.7x | 9.9 / 13.8 |
| DROID3000 (5 paths, 10 pairs) | here | 42.5 ms | 482 ms | 11x | 8.5 / 12.9 |
| | paper | 74 ms | 787 ms | 11x | 14.3 / 19.1 |

The other rows were not compared: droid_100 has no path of 3007 vertices or more (DROID5000), RobotCar needs a registration, the UZH-FPV server did not answer from our network, and the complete NCLT paths take hours. The abstract's 39x is the UZH-FPV row.

| Check | Result |
| --- | --- |
| P1: `fd` against exact FD, NCLT, 2D and 3D, 1000 to 16 000 vertices | 10 of 10 pairs, worst error 6.9e-8 m (limit 1e-5 m; FD about 235 m) |
| P2: speed against Frechet-CUDA, NCLT resampled to 8000 vertices | precision 0.001: 29.7x, 32.6x, 37.5x (three runs), and 75.0x at 16 000; precision of the paper: 60.6x and 52.1x (two runs) |
| P3: 100 000 x 100 000 vertices | finishes, 286.9 s and 287.5 s; FD confirmed by the CPU decision at +/-1e-5 m |
| 829 306 x 987 774 vertices | 236 s, only with our three changes |

**One added line** (nothing else changed; total time printed by the program, median of three runs, one run from 16 000):

| Paths | `fd` | with the line | Steps before / after |
| --- | --- | --- | --- |
| NCLT, 1000 | 92 ms | 13 ms | 29 / 0 |
| NCLT, 2000 | 209 ms | 19 ms | 29 / 0 |
| NCLT, 4000 | 567 ms | 35 ms | 29 / 0 |
| NCLT, 8000 | 1.80 s | 0.090 s | 29 / 0 |
| NCLT, 16 000 | 6.44 s | 0.26 s | 29 / 0 |
| NCLT, 32 000 | 26.4 s | 0.93 s | 29 / 0 |
| DROID1000, 32 other pairs (mean) | 21.2 ms | 10.3 ms | 15.0 / 0.7 |
| DROID3000, 10 pairs (mean) | 43.8 ms | 22.2 ms | 8.5 / 2.2 |
| Generated, 8000, noise 0.02 | 64 ms | 90 ms | 0 / 0 |
| Generated, 8000, noise 0.2 | 1.27 s | 0.091 s | 20 / 0 |
| Generated, 8000, noise 1.0 | 1.47 s | 1.43 s | 23 / 22 |
| Random walks, 8000 | 65 ms | 90 ms | 0 / 0 |
| Random walks, 32 000 | 25.3 s | 1.2 s | 28 / 0 |

The gain is large when FD is equal to the discrete FD. When it is lower, the lower bound is already right but the bisection still has to bring down the upper bound. When the simple bound is already tight, the complete kernel costs about 30 to 40 % more.

With all three changes (`fd_fixed`), 64 000 vertices take 3.4 s instead of 102 s, and 100 000 take 8.3 s instead of 287 s (`run6_scale.log`, `run7_scale_fixed.log`).

The other kernels: discrete FD equals its reference in all 34 pairs; VE-FD in 7 of 34 (`fd`) and 34 of 34 (`fd_fixed`); the forced Memory-Saving mode gives the right FD in 34 of 34.

```
[demo] DROID100: 7 paths, mean length 73, 21 pairs: fd 12.2 ms, 13.0 iterations; Frechet-CUDA 5.0 ms, 13.0 iterations; 0.41x (largest FD difference 0.0005 m)
       paper: 15 ms, 8.4 iterations; 7 ms, 11.8 iterations; 0.46x
[demo] DROID1000: 85 paths, mean length 295, 32 pairs: fd 19.1 ms, 12.4 iterations; Frechet-CUDA 32.2 ms, 14.5 iterations; 1.7x (largest FD difference 0.0004 m)
       paper: 22 ms, 9.9 iterations; 38 ms, 13.8 iterations; 1.7x
[demo] DROID3000: 5 paths, mean length 1260, 10 pairs: fd 42.5 ms, 8.5 iterations; Frechet-CUDA 481.7 ms, 12.9 iterations; 11x (largest FD difference 0.0005 m)
       paper: 74 ms, 14.3 iterations; 787 ms, 19.1 iterations; 11x
[demo] P1 (published fd equals the exact FD on NCLT): PASS
[demo] P2 (at least 10x faster than Frechet-CUDA at the largest length): 52.1x PASS
[demo] P3 (fd finishes on the longest paths): PASS
[demo] RESULT: PASS {'nclt': True, 'speed': True, 'scale': True}
```

## How to reproduce

```bash
git clone -b osrr-docker https://github.com/OpenSourceRoboticsRepos/ZhehuYuan__RobotFD.git
cd ZhehuYuan__RobotFD
docker build -t osrr/zhehuyuan__robotfd:demo .
docker run --rm --gpus all osrr/zhehuyuan__robotfd:demo                      # generated curves only, 10 s
docker/fetch_nclt.sh <data>                                                  # 250 MB
python3 docker/fetch_droid.py <data>/droid                                   # downloads 2 GB, keeps 3 MB
docker run --rm --gpus all --ulimit stack=-1 -v <data>:/data:ro osrr/zhehuyuan__robotfd:demo   # everything, about 20 minutes
docker run --rm --gpus all --ulimit stack=-1 -v <data>:/data:ro osrr/zhehuyuan__robotfd:demo python3 run_demo.py --parts droid   # 1 minute
```

To see the effect of the missing line, add `for (i = 0; i < dims; ++i) d[i] = pa2[i] - pa1[i];` after `double d[dims];` in the kernel `VEFD` and build again: the demo then prints `LB = VE-FD` for all pairs. With this line alone the demo ends with `P3: FAIL`, because of the launch error at 100 000 vertices (step 7). The branch `osrr-replication` of the same fork has all three changes as a patch.

## Limitations / notes

- The pairs of the paper are not published. For DROID we used the public sample; the groups DROID100 and DROID3000 have only 7 and 5 paths. The NCLT sessions, their pairing and the resampling (uniform by index) are our choice; the paper uses NCLT paths of 150 971 vertices or more.
- FD on this NCLT pair is set by one far-away part of the routes (about 235 m) and equals the discrete FD. On such paths VE-FD closes the gap at once.
- Frechet-CUDA does the reachability step on the CPU, which was shared and limited to two cores, so its time varies (54 to 68 s at 8000 vertices, 0.001 precision; DROID1000: 37 and 49 ms for the same pairs in two runs).
- Whether the paper's times and step counts were measured with this version of the VE-FD kernel is not known to us.
- No CPU path exists in the repository; `fdref` is ours. The FD of the full paths was not checked on the CPU; there both bounds of `fd_fixed` are equal.
- `fd` returns 0 after a CUDA error message, so look at its output, not only at the return code.
- All containers ran with two CPUs, builds with at most two jobs per `make`.

## Reviewer note (2026-12-23)

- **Unset array, confirmed in the source.** In the kernel `VEFD`, the part for the right edge computes `ab = pb2 - pb1`; the part for the top edge takes `ab = d[i]`, and `double d[dims];` is never written. The README and Algorithm 1 of the paper define this weight as the distance to the segment (p_i, p_i+1). It costs speed, not correctness, because VE-FD is used only as a lower bound here. A user who takes the printed bound as VE-FD would get a wrong value.
- `free_memory()` frees the interval arrays only `if(oversize)`, and `curve1_size * curve2_size` is a product of two `int`: both seen in the source and in tests.
- **Corrected on 2026-12-23**, during the preparation of the pull request: the paper is public, and the baseline and the GPU are those that we had used; one line alone is enough only up to about 46 000 vertices (an earlier version of this log gave it the gain at 100 000 vertices and the run of the full paths, which need three changes); the gain depends strongly on the paths.
- **Why partial:** the program is right and fast, and one row of Table II is reproduced, but most rows were not compared.
