"""GPU / native port of the ray tracer and the diffraction FFT (phase 2).

The CUDA kernel lives in ../../cuda/optics_trace.h as plain C++ that is also
compiled as host code; this module packs an OpticalSystem into the flat
surface table that header expects and runs it:

* trace_bundle_gpu  -- one GPU thread per ray, compiled at run time with
  NVRTC through CuPy (no nvcc or MSVC needed; `pip install "cupy-cuda12x[ctk]"`).
* psf_from_pupil_gpu -- the zero-padded pupil FFT on the GPU via cuFFT
  (cupy.fft), same normalization as diffraction.psf_from_pupil.
* write_trace_input / read_trace_output -- the binary exchange format of the
  plain-C++ build (cuda/optics_trace_cli.cpp), used to verify the port on
  machines without a GPU.

Everything here is optional: importing this module never requires CuPy, only
calling the GPU functions does (gpu_available() tells you).
"""

import os
import struct
from dataclasses import dataclass

import numpy as np

from .raytrace import _index_of, _unit

SURF_STRIDE = 18
CUDA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "cuda")
HEADER_PATH = os.path.join(CUDA_DIR, "optics_trace.h")


def pack_system(system, wavelength_um: float):
    """Flat float64 surface table (nsurf, SURF_STRIDE) + the initial index.
    Layout documented at the top of cuda/optics_trace.h."""
    rows = []
    for elem in system.elements:
        s = elem.surface
        c, k = s._c_k()
        kind = 2.0 if elem.passthrough else (1.0 if elem.reflective else 0.0)
        n_after = 1.0 if kind else _index_of(elem.material_after, wavelength_um)
        rows.append([c, k, s.semi_diameter, s.aperture_aspect, *s.vertex, *s.rotation.ravel(),
                     kind, n_after])
    return np.array(rows, dtype=np.float64).reshape(len(rows), SURF_STRIDE), \
        float(_index_of(system.initial_medium, wavelength_um))


@dataclass
class NativeTrace:
    """Per-ray results of the native/GPU tracers (cf. raytrace.BundleResult)."""

    final_point: np.ndarray   # (N, 3)
    final_dir: np.ndarray     # (N, 3)
    opl: np.ndarray           # (N,)
    lost_at: np.ndarray       # (N,) int, -1 = valid
    tir: np.ndarray           # (N,) bool

    @property
    def valid(self):
        return self.lost_at < 0


# --- plain C++ exchange format ---------------------------------------------

def write_trace_input(path, system, origins, directions, wavelength_um):
    surf, n0 = pack_system(system, wavelength_um)
    o = np.ascontiguousarray(np.atleast_2d(origins), dtype=np.float64)
    d = np.ascontiguousarray(_unit(np.atleast_2d(directions)), dtype=np.float64)
    with open(path, "wb") as f:
        f.write(struct.pack("<iid", len(surf), len(o), n0))
        f.write(surf.tobytes())
        f.write(o.tobytes())
        f.write(d.tobytes())


def read_trace_output(path, n_rays) -> NativeTrace:
    raw = open(path, "rb").read()
    off = 0

    def take(count, dtype):
        nonlocal off
        a = np.frombuffer(raw, dtype=dtype, count=count, offset=off)
        off += a.nbytes
        return a

    pt = take(3 * n_rays, "<f8").reshape(n_rays, 3)
    dr = take(3 * n_rays, "<f8").reshape(n_rays, 3)
    opl = take(n_rays, "<f8")
    lost = take(n_rays, "<i4")
    tir = take(n_rays, "<i4")
    return NativeTrace(pt.copy(), dr.copy(), opl.copy(), lost.copy(), tir.astype(bool))


# --- CuPy / NVRTC GPU path -----------------------------------------------

def gpu_available() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


_modules = {}


def _kernel(dtype_name):
    """Compile (and cache) the NVRTC module for float32 / float64."""
    import cupy as cp
    if dtype_name not in _modules:
        with open(HEADER_PATH) as f:
            src = f.read()
        real = {"float64": "double", "float32": "float"}[dtype_name]
        src = f"#define OPT_REAL {real}\n" + src
        _modules[dtype_name] = cp.RawModule(code=src, options=("-std=c++11",))
    return _modules[dtype_name].get_function("optics_trace_kernel")


def trace_bundle_gpu(origins, directions, wavelength_um: float, system, dtype: str = "float64",
                     block: int = 128) -> NativeTrace:
    """Trace N rays on the GPU (one thread per ray). Same inputs and
    semantics as raytrace.trace_bundle (minus the per-surface path points)."""
    import cupy as cp
    np_dtype = np.dtype(dtype)
    surf, n0 = pack_system(system, wavelength_um)
    o = np.ascontiguousarray(np.atleast_2d(origins), dtype=np_dtype)
    d = np.ascontiguousarray(_unit(np.atleast_2d(directions)), dtype=np_dtype)
    n = o.shape[0]

    g_surf, g_o, g_d = cp.asarray(surf.astype(np_dtype)), cp.asarray(o), cp.asarray(d)
    out_p = cp.empty((n, 3), dtype=np_dtype)
    out_d = cp.empty((n, 3), dtype=np_dtype)
    out_opl = cp.empty(n, dtype=np_dtype)
    out_lost = cp.empty(n, dtype=cp.int32)
    out_tir = cp.empty(n, dtype=cp.int32)

    kernel = _kernel(dtype)
    n0_arg = np_dtype.type(n0)
    kernel(((n + block - 1) // block,), (block,),
           (g_surf, np.int32(len(surf)), n0_arg, g_o, g_d, np.int32(n), out_p, out_d, out_opl,
            out_lost, out_tir))
    return NativeTrace(cp.asnumpy(out_p).astype(np.float64), cp.asnumpy(out_d).astype(np.float64),
                       cp.asnumpy(out_opl).astype(np.float64), cp.asnumpy(out_lost),
                       cp.asnumpy(out_tir).astype(bool))


def psf_from_pupil_gpu(pupil, pad_factor: int = 4):
    """GPU version of diffraction.psf_from_pupil (cuFFT). Returns a NumPy
    array normalized to unit total energy."""
    import cupy as cp
    ny, nx = pupil.shape
    py, px = ny * pad_factor, nx * pad_factor
    padded = cp.zeros((py, px), dtype=cp.complex128)
    oy, ox = (py - ny) // 2, (px - nx) // 2
    padded[oy:oy + ny, ox:ox + nx] = cp.asarray(pupil)
    field = cp.fft.fftshift(cp.fft.fft2(cp.fft.ifftshift(padded)))
    psf = cp.abs(field) ** 2
    psf /= psf.sum()
    return cp.asnumpy(psf)
