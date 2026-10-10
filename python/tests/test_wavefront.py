"""Ray-trace -> wave-aberration bridge (wavefront.py): true reference sphere,
2D pupil, any field angle. Validated against independent physics:

* parabola: zero on-axis, and the off-axis comet length equals the textbook
  third-order (Seidel) coma 3*theta/(16*N^2) * f;
* geometric/wave consistency: the PSF centroid from the FFT equals the
  exit-pupil-averaged geometric ray offset (checks sign, orientation and
  scale of the whole OPD -> PSF mapping end to end);
* insensitivity to the reference-sphere radius (second order, see module doc).
"""

import math

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from optics.diffraction import psf_centroid, psf_from_wavefront
from optics.systems import newtonian_telescope, plano_convex_singlet
from optics.wavefront import compute_wavefront, opd_radial_profile

WL = 0.55


def test_opd_is_near_zero_near_axis_and_grows_with_height():
    """Radial profile on the true reference sphere: ~0 at the center (the
    chief ray), then growing monotonically in magnitude -- undercorrected
    spherical aberration of a simple singlet, consistent with the direction
    confirmed directly in test_raytrace.py."""
    system = plano_convex_singlet(focal_length_mm=100.0)
    heights, opd_waves = opd_radial_profile(system, wavelength_um=0.5876, n_samples=16)
    assert abs(opd_waves[0]) < 1e-3
    assert not np.any(np.isnan(opd_waves))
    assert np.all(np.diff(np.abs(opd_waves)) >= -1e-9)
    assert abs(opd_waves[-1]) > 1.0


def test_parabola_on_axis_is_diffraction_perfect():
    t = newtonian_telescope(200.0, 5.0)
    assert compute_wavefront(t.system, WL).rms_waves() < 1e-3


def test_image_space_na_matches_f_number():
    t = newtonian_telescope(200.0, 5.0)
    wf = compute_wavefront(t.system, WL)
    assert abs(wf.na_image - 0.1) / 0.1 < 5e-3          # NA = 1/(2 F#)
    assert abs(wf.ref_radius - 1000.0) < 1e-3          # exit pupil at the mirror


def test_parabola_coma_matches_seidel_formula():
    """Tangential coma of a paraboloid with its stop at the mirror:
    comet length = 3*theta/(16*N^2) * f (small field). The traced comet tail
    (distance from the chief ray to the far end along the field direction)
    must agree within 3%."""
    t = newtonian_telescope(200.0, 5.0)
    theta = math.radians(0.1)
    wf = compute_wavefront(t.system, WL, field_angle_y=theta)
    ex, ey = wf.spot_offsets()
    tail = np.max(np.abs(ey))
    expected = 3.0 * theta * t.focal_length_mm / (16.0 * 5.0 ** 2)
    assert abs(tail - expected) / expected < 0.03
    # coma is odd: wavefront RMS grows linearly with field angle
    wf2 = compute_wavefront(t.system, WL, field_angle_y=2 * theta)
    assert abs(wf2.rms_waves() / wf.rms_waves() - 2.0) < 0.05


def _exit_weighted_centroid(wf, n):
    opd, mask, rho = wf.to_grid(n)
    pitch = 2 * rho / n
    c = (np.arange(n) - (n - 1) / 2) * pitch
    gx, gy = np.meshgrid(c, c)
    pts = np.stack([wf.xi, wf.eta], axis=1)
    ex, ey = wf.spot_offsets()
    m = mask > 0
    return (LinearNDInterpolator(pts, ex)(gx, gy)[m].mean(),
            LinearNDInterpolator(pts, ey)(gx, gy)[m].mean())


def test_psf_centroid_equals_geometric_centroid():
    """The FFT PSF first moment equals the pupil-averaged transverse ray
    aberration (both in the wavefront's e1/e2 image frame). Ties the sign,
    orientation and mm scale of the diffraction stage to the ray trace."""
    for system, theta in ((newtonian_telescope(200.0, 5.0).system, math.radians(0.25)),
                          (plano_convex_singlet(100.0, aperture_diameter_mm=10.0), math.radians(1.0))):
        wf = compute_wavefront(system, WL, field_angle_y=theta)
        gx, gy = _exit_weighted_centroid(wf, 256)
        psf, pitch = psf_from_wavefront(wf, n=256, pad_factor=4)
        cx, cy = psf_centroid(psf, pitch)
        scale = max(abs(gy), 1e-9)
        assert abs(cx - gx) < 0.02 * scale + 1e-6
        assert abs(cy - gy) < 0.02 * scale + 1e-6
        assert abs(gy) > 1e-4          # the check is not vacuous


def test_reference_radius_choice_is_second_order():
    """Halving or doubling the reference-sphere radius changes the RMS wave
    aberration of the (strongly aberrated) f/5 singlet by only a few
    percent -- see wavefront.py's module docstring for why."""
    system = plano_convex_singlet(100.0)
    base_wf = compute_wavefront(system, WL)
    base = base_wf.rms_waves()
    for factor in (0.5, 2.0):
        wf = compute_wavefront(system, WL, ref_radius=base_wf.ref_radius * factor)
        assert abs(wf.rms_waves() - base) / base < 0.05


def test_grid_mask_matches_circular_pupil_area():
    t = newtonian_telescope(200.0, 5.0)
    wf = compute_wavefront(t.system, WL)
    _, mask, _ = wf.to_grid(256)
    assert abs(mask.sum() / (math.pi * 128 ** 2) - 1.0) < 0.01
