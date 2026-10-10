#!/usr/bin/env python3
"""Benchmark: rays/second of the vectorized NumPy tracer vs. the CUDA kernel
(double and single precision) on a folded Newtonian, plus the pupil FFT on
CPU vs. cuFFT. Needs CuPy + a CUDA device.

Usage: python gpu_benchmark.py [n_rays]   (default 2,000,000)
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optics.diffraction import circular_aperture_mask, psf_from_pupil, pupil_function
from optics.gpu import gpu_available, psf_from_pupil_gpu, trace_bundle_gpu
from optics.raytrace import collimated_origins, field_direction, trace_bundle
from optics.systems import newtonian_telescope

WL = 0.55


def timed(fn, repeat=3):
    fn()  # warm-up (kernel compile / caches)
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def main():
    if not gpu_available():
        sys.exit("no CuPy/CUDA device available")
    import cupy as cp
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    system = newtonian_telescope(200.0, 5.0).folded_system
    rng = np.random.default_rng(1)
    r = 100.0 * np.sqrt(rng.random(n)) * 0.999
    a = 2 * math.pi * rng.random(n)
    direction = field_direction(math.radians(0.05))
    origins = collimated_origins(system, r * np.cos(a), r * np.sin(a), direction)
    dirs = np.tile(direction, (n, 1))

    print(f"{cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}, {n:,} rays, folded Newtonian")
    t_cpu, ref = timed(lambda: trace_bundle(origins, dirs, WL, system), repeat=1)
    print(f"  NumPy (vectorized, 1 CPU thread): {t_cpu:7.3f} s  {n / t_cpu / 1e6:8.2f} Mrays/s")
    for dtype in ("float64", "float32"):
        t, res = timed(lambda: trace_bundle_gpu(origins, dirs, WL, system, dtype=dtype))
        ok = ref.valid & res.valid
        err = np.max(np.abs(res.final_point[ok] - ref.final_point[ok]))
        print(f"  GPU {dtype}  (incl. host<->device copies): {t:7.3f} s  {n / t / 1e6:8.2f} Mrays/s"
              f"  speedup {t_cpu / t:5.1f}x  max |dx| {err:.1e} mm")

    m = 1024
    mask = circular_aperture_mask((m, m), radius_px=m / 2, obstruction_ratio=0.25)
    pupil = pupil_function(mask, np.zeros((m, m)))
    t_np, _ = timed(lambda: psf_from_pupil(pupil, pad_factor=2), repeat=2)
    t_gpu, _ = timed(lambda: psf_from_pupil_gpu(pupil, pad_factor=2), repeat=2)
    print(f"  pupil FFT {m}x{m} padded to {2 * m}x{2 * m}: NumPy {t_np * 1e3:7.1f} ms, "
          f"cuFFT {t_gpu * 1e3:7.1f} ms (incl. transfers), {t_np / t_gpu:.1f}x")


if __name__ == "__main__":
    main()
