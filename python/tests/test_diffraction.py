"""Validation: FFT-based diffraction pipeline against the closed-form Airy
pattern (DESIGN.md section 8). This is the first validation target because
it exercises diffraction.py independent of any lens/ray-tracing code.
"""

import pytest


@pytest.mark.skip(reason="pending diffraction.py implementation")
def test_unobstructed_circular_aperture_matches_airy_pattern():
    """PSF from an unobstructed circular pupil should match the analytic
    Airy pattern I(theta) = I0*[2*J1(x)/x]^2 to within numerical tolerance."""


@pytest.mark.skip(reason="pending diffraction.py implementation")
def test_first_dark_ring_matches_rayleigh_criterion():
    """First dark ring should land at sin(theta) ~= 1.22 * lambda / D."""


@pytest.mark.skip(reason="pending diffraction.py implementation")
def test_central_obstruction_increases_ring_energy():
    """An annular pupil (secondary-mirror obstruction) should show more
    energy in the diffraction rings relative to the Airy core than the
    unobstructed case -- qualitative check against known telescope PSF
    behavior, not just 'it runs'."""
