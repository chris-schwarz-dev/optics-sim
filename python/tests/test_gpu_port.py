"""Verification of the native/GPU port (cuda/optics_trace.h) against the
NumPy tracer, rays and all.

* C++ host build (needs g++): the exact kernel source compiled as plain C++
  and run on the same rays -- bitwise-level agreement expected (1e-9).
* GPU build (needs CuPy + a CUDA device): the same source compiled by NVRTC
  and run on the GPU, double precision (1e-9) and single precision (loose).
* cuFFT PSF vs. the NumPy PSF.

Each skips cleanly when its toolchain/hardware is missing.
"""

import math
import os
import shutil
import subprocess

import numpy as np
import pytest

from optics.diffraction import circular_aperture_mask, psf_from_pupil, pupil_function
from optics.gpu import (HEADER_PATH, CUDA_DIR, gpu_available, psf_from_pupil_gpu, read_trace_output,
                        trace_bundle_gpu, write_trace_input)
from optics.raytrace import (OpticalSystem, SurfaceElement, collimated_origins, field_direction,
                             trace_bundle)
from optics.surfaces import PlaneSurface
from optics.systems import achromatic_doublet, newtonian_telescope, plano_convex_singlet
from optics.wavefront import polar_pupil_samples

WL = 0.5876


def _cases():
    """(name, system, field_angle_y) -- covers refraction, dispersion, mirrors,
    a tilted fold, off-axis fields and rays that vignette."""
    t = newtonian_telescope(200.0, 5.0)
    tilted = achromatic_doublet(100.0)
    for el in tilted.elements:
        el.surface.tilt_x = math.radians(0.7)
        el.surface.decenter = (0.2, -0.1)
    stop_lens = plano_convex_singlet(100.0, aperture_diameter_mm=20.0, center_thickness_mm=3.0)
    stop_system = OpticalSystem(
        [SurfaceElement(PlaneSurface(vertex_z=-20.0, semi_diameter=8.0), passthrough=True)] + stop_lens.elements,
        stop_lens.initial_medium, stop_index=0)
    return [
        ("stop_ahead_of_singlet", stop_system, math.radians(1.0)),
        ("singlet", plano_convex_singlet(100.0, aperture_diameter_mm=20.0), 0.0),
        ("doublet_offaxis", achromatic_doublet(100.0), math.radians(2.0)),
        ("tilted_decentered_doublet", tilted, 0.0),
        ("parabola", t.system, math.radians(0.3)),
        ("folded_newtonian_vignetting", t.folded_system, math.radians(0.5)),
    ]


def _rays(system, field):
    xy = polar_pupil_samples(system.elements[0].surface.semi_diameter * 1.05, 40, 60)
    direction = field_direction(field)
    origins = collimated_origins(system, xy[:, 0], xy[:, 1], direction)
    return origins, np.tile(direction, (len(origins), 1))


def _assert_matches(native, ref, atol, check_opl=True):
    assert np.array_equal(native.lost_at, ref.lost_at)
    assert np.array_equal(native.tir, ref.tir)
    ok = ref.valid
    assert np.allclose(native.final_point[ok], ref.final_point[ok], atol=atol)
    assert np.allclose(native.final_dir[ok], ref.final_dir[ok], atol=atol)
    if check_opl:
        assert np.allclose(native.opl[ok], ref.opl[ok], atol=atol)


def test_cases_exercise_hits_and_misses():
    seen_lost = False
    for name, system, field in _cases():
        o, d = _rays(system, field)
        res = trace_bundle(o, d, WL, system)
        assert res.valid.sum() > 100, name
        seen_lost |= bool((~res.valid).any())
    assert seen_lost


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not available")
def test_cpp_build_matches_numpy(tmp_path):
    exe = tmp_path / "optics_trace_cli.exe"
    src = os.path.join(CUDA_DIR, "optics_trace_cli.cpp")
    subprocess.run(["g++", "-O2", "-std=c++11", "-o", str(exe), src], check=True, capture_output=True)
    for name, system, field in _cases():
        o, d = _rays(system, field)
        inp, out = tmp_path / f"{name}.in", tmp_path / f"{name}.out"
        write_trace_input(inp, system, o, d, WL)
        subprocess.run([str(exe), str(inp), str(out)], check=True)
        _assert_matches(read_trace_output(out, len(o)), trace_bundle(o, d, WL, system), atol=1e-9)


@pytest.mark.skipif(not gpu_available(), reason="CuPy / CUDA device not available")
def test_gpu_double_precision_matches_numpy():
    for name, system, field in _cases():
        o, d = _rays(system, field)
        _assert_matches(trace_bundle_gpu(o, d, WL, system, dtype="float64"),
                        trace_bundle(o, d, WL, system), atol=1e-9)


@pytest.mark.skipif(not gpu_available(), reason="CuPy / CUDA device not available")
def test_gpu_single_precision_is_close():
    """float32: positions agree to ~1e-3 mm over a 100-1000 mm system;
    status flags may differ only for rays within float rounding of an edge."""
    for name, system, field in _cases():
        o, d = _rays(system, field)
        g = trace_bundle_gpu(o, d, WL, system, dtype="float32")
        ref = trace_bundle(o, d, WL, system)
        both = ref.valid & g.valid
        assert (ref.valid != g.valid).sum() <= 0.002 * len(o), name
        assert np.allclose(g.final_point[both], ref.final_point[both], atol=2e-3, rtol=1e-4), name
        assert np.allclose(g.final_dir[both], ref.final_dir[both], atol=1e-5), name


@pytest.mark.skipif(not gpu_available(), reason="CuPy / CUDA device not available")
def test_gpu_fft_psf_matches_numpy():
    n = 128
    mask = circular_aperture_mask((n, n), radius_px=n / 2, obstruction_ratio=0.3)
    opd = 0.3 * np.random.default_rng(0).standard_normal((n, n)).cumsum(0).cumsum(1) / n
    pupil = pupil_function(mask, opd)
    ref = psf_from_pupil(pupil, pad_factor=4)
    got = psf_from_pupil_gpu(pupil, pad_factor=4)
    assert np.max(np.abs(got - ref)) < 1e-12 * ref.max() + 1e-15
