"""Angular-spectrum propagation and through-focus PSF, validated against
closed-form results that do not depend on this code:

* Gaussian beam: w(z) = w0 sqrt(1 + (z/zR)^2), zR = pi w0^2 / lambda
* circular aperture, on-axis Fresnel intensity: I/I0 = 4 sin^2(pi a^2 / (2 lambda z))
* Poisson/Arago spot: an opaque disc leaves the on-axis intensity at I0
* Talbot self-imaging of a periodic field at z_T and the half-period shift at z_T/2
* energy conservation, forward/backward invertibility
* through-focus: normalized axial intensity of a perfect lens, sinc^2(u/4),
  u = 2 pi NA^2 z / lambda (first zero at 2 lambda / NA^2)
"""

import math

import numpy as np

from optics.propagation import (angular_spectrum, axial_intensity, fresnel_number, intensity,
                                psf_at_defocus, second_moment_radius)
from optics.systems import newtonian_telescope
from optics.wavefront import compute_wavefront

WL = 0.55          # um
LAM = WL * 1e-3    # mm


def _grid(n, pitch):
    c = (np.arange(n) - n / 2) * pitch
    return np.meshgrid(c, c)


def test_gaussian_beam_width_follows_theory():
    n, pitch, w0 = 512, 0.01, 0.4            # mm
    x, y = _grid(n, pitch)
    field = np.exp(-(x ** 2 + y ** 2) / w0 ** 2)
    z_r = math.pi * w0 ** 2 / LAM
    for z in (0.5 * z_r, z_r, 2 * z_r):
        out = angular_spectrum(field, pitch, WL, z)
        w = second_moment_radius(intensity(out), pitch)
        assert abs(w / (w0 * math.sqrt(1 + (z / z_r) ** 2)) - 1) < 0.01, z


def test_energy_conserved_and_backpropagation_inverts():
    n, pitch = 256, 0.005
    x, y = _grid(n, pitch)
    field = np.exp(-(x ** 2 + y ** 2) / 0.1 ** 2) * np.exp(1j * 30 * x)
    out = angular_spectrum(field, pitch, WL, 5.0, band_limit=False, pad_factor=4)
    assert abs(intensity(out).sum() / intensity(field).sum() - 1) < 1e-3
    back = angular_spectrum(out, pitch, WL, -5.0, band_limit=False, pad_factor=4)
    assert np.max(np.abs(back - field)) < 1e-3


def test_circular_aperture_on_axis_fresnel_zones():
    """On-axis intensity behind a circular aperture (plane-wave illumination)
    oscillates as 4 sin^2(pi N_F / 2) with the Fresnel number N_F = a^2/(lambda z)."""
    n, pitch, a = 1024, 0.004, 0.25          # mm; window 4.1 mm
    x, y = _grid(n, pitch)
    field = ((x ** 2 + y ** 2) <= a ** 2).astype(complex)
    for z in (60.0, 90.0, 140.0, 250.0, 500.0):     # N_F between ~2.3 and 0.2
        out = angular_spectrum(field, pitch, WL, z, pad_factor=2)
        on_axis = intensity(out)[n // 2, n // 2]
        expected = 4 * math.sin(math.pi * fresnel_number(a, z, WL) / 2) ** 2
        assert abs(on_axis - expected) < 0.06 * max(expected, 1.0) + 0.03, (z, on_axis, expected)


def test_poisson_spot_behind_opaque_disc():
    """Disc of radius a inside a circular window of radius b. On-axis Fresnel
    amplitude is exp(i pi N_a) - exp(i pi N_b) (N = r^2/(lambda z)), so
    I = 2 - 2 cos(pi (N_b - N_a)); for b -> infinity the spot has |U| = 1,
    the Arago/Poisson spot (full brightness on the axis behind a disc)."""
    n, pitch, a, b, z = 1024, 0.004, 0.4, 1.9, 400.0
    x, y = _grid(n, pitch)
    r2 = x ** 2 + y ** 2
    field = ((r2 > a ** 2) & (r2 <= b ** 2)).astype(complex)
    out = angular_spectrum(field, pitch, WL, z, pad_factor=2)
    expected = 2 - 2 * math.cos(math.pi * (fresnel_number(b, z, WL) - fresnel_number(a, z, WL)))
    assert abs(intensity(out)[n // 2, n // 2] - expected) < 0.06 * max(expected, 1.0) + 0.02
    # and the spot really is there: far brighter than a geometric shadow (0)
    assert intensity(out)[n // 2, n // 2] > 0.2


def test_talbot_self_imaging():
    """A periodic field repeats at z_T = lambda / (1 - sqrt(1 - lambda^2/d^2))
    (the exact, non-paraxial Talbot distance) and is shifted by half a period at z_T/2."""
    d = 0.05                                          # mm period, 10 samples per period... see below
    pitch = d / 32
    n = 32 * 40                                       # exactly 40 periods -> perfectly periodic window
    x = (np.arange(n) - n / 2) * pitch
    row = 1.0 + 0.5 * np.cos(2 * np.pi * x / d) + 0.25 * np.cos(4 * np.pi * x / d)
    field = np.tile(row, (n // 8, 1)).astype(complex)  # y-extent irrelevant (no y structure)
    z_t = LAM / (1 - math.sqrt(1 - (LAM / d) ** 2))
    kw = dict(band_limit=False, pad_factor=1)
    at_zt = intensity(angular_spectrum(field, pitch, WL, z_t, **kw))[0]
    at_half = intensity(angular_spectrum(field, pitch, WL, z_t / 2, **kw))[0]
    ref = intensity(field)[0]
    assert np.max(np.abs(at_zt - ref)) < 1e-6 * ref.max()
    half_period_shift = np.roll(ref, 16)               # 16 samples = d/2
    assert np.max(np.abs(at_half - half_period_shift)) < 1e-6 * ref.max()


def test_axial_intensity_matches_lommel_sinc_squared():
    """Perfect f/5 paraboloid: normalized axial intensity follows
    sinc^2(u/4), u = 2 pi NA^2 delta / lambda (paraxial theory; the exact
    spherical-wave path used here differs at O(NA^2) ~ 1%). First axial
    zero at delta = 2 lambda / NA^2 = 110 um."""
    wf = compute_wavefront(newtonian_telescope(200.0, 5.0).system, WL)
    na = wf.na_image
    deltas = np.linspace(-0.2, 0.2, 21)               # mm
    got = axial_intensity(wf, deltas, n=128, pad_factor=2)
    u = 2 * np.pi * na ** 2 * deltas / LAM
    ref = np.sinc(u / (4 * np.pi)) ** 2
    assert np.max(np.abs(got - ref)) < 0.02
    zero = 2 * LAM / na ** 2
    assert axial_intensity(wf, [zero], n=128, pad_factor=2)[0] < 0.01


def test_defocus_symmetric_for_perfect_lens_and_broadens_the_spot():
    wf = compute_wavefront(newtonian_telescope(200.0, 5.0).system, WL)
    plus, _ = psf_at_defocus(wf, +0.08, n=128, pad_factor=4)
    minus, _ = psf_at_defocus(wf, -0.08, n=128, pad_factor=4)
    focus, _ = psf_at_defocus(wf, 0.0, n=128, pad_factor=4)
    assert np.max(np.abs(plus - minus)) < 0.02 * plus.max()          # aberration-free -> symmetric
    assert plus.max() < 0.5 * focus.max()
