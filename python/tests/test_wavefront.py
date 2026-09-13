"""Basic correctness check for the ray-trace -> OPD bridge (wavefront.py),
independent of the diffraction pipeline it feeds. Not one of DESIGN.md
section 8's four original validation targets (none of those actually
require this bridge -- diffraction.py is validated standalone against the
Airy pattern, and the singlet/parabola aberration behavior is validated
directly on ray-trace output) but a reasonable minimum check on its own,
per project_guidelines.md's 'each added layer validated on its own' rule.
"""

import numpy as np

from optics.systems import plano_convex_singlet
from optics.wavefront import opd_radial_profile


def test_opd_is_zero_near_axis_and_grows_with_height():
    """By construction (opd_radial_profile references the smallest sampled
    height as OPD=0), the near-axis OPD is trivially zero -- the real
    check is that OPD then grows monotonically with pupil height, matching
    the undercorrected spherical aberration direction already confirmed
    directly on ray-trace output in test_raytrace.py
    (test_marginal_ray_focuses_shorter_than_paraxial_ray)."""
    system = plano_convex_singlet(focal_length_mm=100.0)
    heights, opd_waves = opd_radial_profile(system, wavelength_um=0.5876, n_samples=16)

    assert opd_waves[0] == 0.0
    assert not np.any(np.isnan(opd_waves))
    # Monotonically non-decreasing in magnitude across the aperture --
    # spherical aberration grows with height, it doesn't oscillate for a
    # simple uncorrected singlet.
    assert np.all(np.diff(np.abs(opd_waves)) >= -1e-9)
    assert abs(opd_waves[-1]) > 0.0
