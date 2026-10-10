"""MTF (diffraction.mtf_from_psf and friends), validated against the
closed-form diffraction-limited MTF of a circular aperture and against the
well-known effect of a central obstruction.
"""

import math

import numpy as np

from optics.diffraction import (diffraction_limited_mtf, mtf_axis_slices, mtf_frequencies,
                                mtf_from_psf, psf_from_wavefront)
from optics.systems import achromatic_doublet, newtonian_telescope, plano_convex_singlet
from optics.wavefront import compute_wavefront

WL = 0.55
N, PAD = 256, 4


def _mtf_curve(wf, **kw):
    psf, pitch = psf_from_wavefront(wf, n=N, pad_factor=PAD, **kw)
    nu, mx, my = mtf_axis_slices(psf, pitch)
    return nu, mx, my


def _cutoff(wf):
    return 2.0 * wf.na_image / (wf.wavelength_um * 1e-3)


def test_mtf_is_one_at_zero_frequency_and_axis_is_correct():
    wf = compute_wavefront(newtonian_telescope(200.0, 5.0).system, WL)
    psf, pitch = psf_from_wavefront(wf, n=N, pad_factor=PAD)
    mtf = mtf_from_psf(psf)
    m = mtf.shape[0]
    assert abs(mtf[m // 2, m // 2] - 1.0) < 1e-12
    nu = mtf_frequencies(pitch, m)
    assert nu[m // 2] == 0.0 and abs(nu[m // 2 + 1] - 1.0 / (m * pitch)) < 1e-9


def test_perfect_parabola_matches_analytic_mtf():
    """On-axis paraboloid = diffraction-limited circular aperture. The
    FFT-derived MTF must match (2/pi)(acos s - s sqrt(1-s^2)), s = nu/nu_c,
    cutoff nu_c = 2 NA / lambda, along both axes, to within 0.02 absolute."""
    wf = compute_wavefront(newtonian_telescope(200.0, 5.0).system, WL)
    nu, mx, my = _mtf_curve(wf)
    ref = diffraction_limited_mtf(nu, WL, wf.na_image)
    below = nu < 1.5 * _cutoff(wf)
    assert np.max(np.abs(mx[below] - ref[below])) < 0.02
    assert np.max(np.abs(my[below] - ref[below])) < 0.02
    # essentially no contrast beyond the cutoff
    assert np.max(mx[nu > 1.05 * _cutoff(wf)]) < 0.01


def test_cutoff_frequency_is_one_over_lambda_f_number():
    wf = compute_wavefront(newtonian_telescope(200.0, 5.0).system, WL)
    expected = 1.0 / (WL * 1e-3 * 5.0)       # 1/(lambda * F#) cycles/mm
    assert abs(_cutoff(wf) - expected) / expected < 5e-3


def test_central_obstruction_lowers_midfrequency_contrast():
    wf = compute_wavefront(newtonian_telescope(200.0, 5.0).system, WL)
    nu, clear, _ = _mtf_curve(wf)
    _, obstructed, _ = _mtf_curve(wf, obstruction_ratio=0.35)
    band = (nu > 0.15 * _cutoff(wf)) & (nu < 0.6 * _cutoff(wf))
    assert np.all(obstructed[band] < clear[band])
    assert obstructed[band].mean() < 0.85 * clear[band].mean()


def test_aberrated_singlet_has_less_contrast_than_corrected_doublet():
    singlet = compute_wavefront(plano_convex_singlet(100.0, aperture_diameter_mm=10.0), WL)
    doublet = compute_wavefront(achromatic_doublet(100.0), WL)
    nu_s, ms, _ = _mtf_curve(singlet)
    nu_d, md, _ = _mtf_curve(doublet)
    # at half the (individual) cutoff
    i_s = np.argmin(np.abs(nu_s - 0.5 * _cutoff(singlet)))
    i_d = np.argmin(np.abs(nu_d - 0.5 * _cutoff(doublet)))
    ref_half = diffraction_limited_mtf(0.5 * _cutoff(doublet), WL, doublet.na_image)
    assert md[i_d] > 0.9 * ref_half            # doublet ~ diffraction limited
    assert ms[i_s] < 0.9 * diffraction_limited_mtf(0.5 * _cutoff(singlet), WL, singlet.na_image)


def test_off_axis_coma_splits_the_two_axis_curves():
    wf = compute_wavefront(newtonian_telescope(200.0, 5.0).system, WL, field_angle_y=math.radians(0.1))
    nu, mx, my = _mtf_curve(wf)
    band = (nu > 0.1 * _cutoff(wf)) & (nu < 0.6 * _cutoff(wf))
    assert np.max(np.abs(mx[band] - my[band])) > 0.05
