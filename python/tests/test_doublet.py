"""Achromatic doublet (systems.achromatic_doublet): the design should hit its
focal length and be dramatically better corrected than a singlet, checked
by exact ray tracing rather than by trusting the thin-lens design equations."""

import math

from optics.materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM
from optics.raytrace import effective_focal_length
from optics.systems import achromatic_doublet, plano_convex_singlet
from optics.wavefront import compute_wavefront, paraxial_focus_z


def test_traced_focal_length_matches_request():
    for f in (60.0, 100.0, 250.0):
        assert abs(effective_focal_length(achromatic_doublet(f)) - f) < 1e-3 * f


def test_chromatic_focal_shift_far_smaller_than_singlet():
    """Longitudinal chromatic aberration F-C: a singlet shifts the focus by
    ~f/V (about 1.5 mm for N-BK7 at f=100); the doublet's residual is the
    secondary spectrum (~f/2000-ish), at least 20x smaller."""
    doublet, singlet = achromatic_doublet(100.0), plano_convex_singlet(100.0)

    def shift(system):
        return abs(paraxial_focus_z(system, wavelength_um=FRAUNHOFER_F_UM)
                   - paraxial_focus_z(system, wavelength_um=FRAUNHOFER_C_UM))

    assert shift(singlet) > 1.0
    assert shift(doublet) < shift(singlet) / 20.0


def test_doublet_is_nearly_diffraction_limited_at_f10():
    """On-axis RMS wavefront error below the Maréchal 0.07-wave threshold at
    the d line (a plain f/5 singlet is ~1.4 waves)."""
    assert compute_wavefront(achromatic_doublet(100.0), FRAUNHOFER_D_UM).rms_waves() < 0.07


def test_second_flint_and_crown_flint_order_validation():
    # a stronger flint needs a weaker flint power -> different radii, still hits f
    system = achromatic_doublet(100.0, flint="N-SF5")
    assert abs(effective_focal_length(system) - 100.0) < 0.1
    try:
        achromatic_doublet(100.0, crown="N-F2", flint="N-BK7")
    except ValueError:
        return
    raise AssertionError("expected ValueError for swapped crown/flint")
