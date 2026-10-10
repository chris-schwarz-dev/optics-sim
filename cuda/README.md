# cuda/ — native and CUDA port of the ray tracer

`optics_trace.h` is a single C++ source for an exact sequential ray tracer
(conic/plane intersection, vector Snell's law, mirrors, tilt/decenter,
elliptical apertures, optical path length). It mirrors `python/optics/raytrace.py`
and is compiled three ways:

| Build | File | Status |
|---|---|---|
| Host C++ reference | `optics_trace_cli.cpp` (`g++ -O2 -std=c++11`) | built and verified in `python/tests/test_gpu_port.py` |
| CUDA via NVRTC (CuPy) | loaded by `python/optics/gpu.py` | run on an RTX 3050 Ti, verified against NumPy |
| CUDA via nvcc | `optics_trace.cu` (`-ptx`, see the file) | **not built here** — no nvcc / MSVC on the dev machine |

Precision: double by default, `-DOPT_REAL=float` for single (the Python
wrapper takes `dtype="float32"`). One thread per ray; surface table layout is
documented at the top of the header.

Verification: C++ and GPU double precision match the NumPy tracer to 1e-9
(observed 3e-13 mm) on a singlet, an off-axis doublet, a tilted+decentered
doublet, a parabola, and the folded Newtonian with vignetting; float32 to
~1.5e-4 mm. The FFT stage uses cuFFT through CuPy (`psf_from_pupil_gpu`).

Benchmark (`python/scripts/gpu_benchmark.py`, 2M rays, including host↔device
copies): NumPy 0.74 Mrays/s, GPU 8.6 (double) / 9.6 (float) Mrays/s; 1024²
pupil FFT padded to 2048²: 508 ms vs 32 ms.
