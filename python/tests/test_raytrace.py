"""Validation: exact ray tracer against known textbook / reference-tool
results (DESIGN.md section 8).
"""

import pytest


@pytest.mark.skip(reason="pending raytrace.py + systems.py implementation")
def test_plano_convex_singlet_spherical_aberration_matches_reference():
    """Longitudinal spherical aberration for a known plano-convex singlet
    at a given f-number should match a textbook worked example or an
    equivalent rayoptics/rayopt run of the same prescription -- not an
    internally invented 'expected' number."""


@pytest.mark.skip(reason="pending raytrace.py + systems.py implementation")
def test_parabola_has_zero_on_axis_spherical_aberration():
    """A parabolic mirror's defining property: perfect on-axis focus."""


@pytest.mark.skip(reason="pending raytrace.py + systems.py implementation")
def test_parabola_shows_off_axis_coma():
    """Coma should grow with field angle for a parabolic mirror -- the
    classic Newtonian telescope tradeoff."""
