"""Validation: exact ray tracer against known/derivable optical behavior
(DESIGN.md section 8, as revised during implementation -- see each test's
docstring for what it actually checks and why that's a safe reference
point rather than an invented number).
"""

import math

from optics.materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM
from optics.raytrace import axis_crossing_z, point_at_z, trace_heights
from optics.systems import newtonian_telescope, plano_convex_singlet


def _focus_at_height(system, height, wavelength_um=FRAUNHOFER_D_UM):
    """Axis crossing for a single ray at the given height -- the building
    block for both the 'paraxial focus' and 'marginal ray' reference
    points below."""
    fan = trace_heights(system, field_angle=0.0, wavelengths_um=[wavelength_um], heights=[height])
    result = fan[wavelength_um][0]
    assert not result.vignetted
    return axis_crossing_z(result.path[-1], result.final_direction)


def test_paraxial_focus_is_self_consistent():
    """As ray height -> 0, the axis crossing should converge to a single,
    height-independent point -- confirms a well-defined paraxial focus
    emerges from the exact tracer (no paraxial approximation is built in
    anywhere), checked at two very small heights against each other rather
    than against an external formula."""
    system = plano_convex_singlet(focal_length_mm=100.0)
    z_small = _focus_at_height(system, height=1e-3)
    z_smaller = _focus_at_height(system, height=1e-4)
    assert abs(z_small - z_smaller) < 1e-4


def test_paraxial_focus_roughly_matches_thin_lens_estimate():
    """Loosely cross-checks the self-consistent paraxial focus (previous
    test) against the thin-lens lensmaker-equation focal length used to
    size the lens (systems.plano_convex_singlet). Deliberately generous
    tolerance: a real (thick) lens's principal plane shifts by roughly the
    order of its center thickness relative to the thin-lens idealization,
    so exact agreement isn't expected -- only rough agreement."""
    focal_length_mm = 100.0
    system = plano_convex_singlet(focal_length_mm=focal_length_mm)
    z_paraxial = _focus_at_height(system, height=1e-4)
    lens_back_z = system.elements[-1].surface.vertex_z
    back_focal_distance = z_paraxial - lens_back_z
    assert abs(back_focal_distance - focal_length_mm) < 0.1 * focal_length_mm


def test_marginal_ray_focuses_shorter_than_paraxial_ray():
    """Undercorrected spherical aberration: for a simple positive singlet
    (convex side facing the incoming collimated beam), the full-aperture
    marginal ray crosses the axis closer to the lens than the near-axial
    (paraxial) ray. This is the standard, well-documented direction of
    spherical aberration for this lens shape (Hecht, Optics, ch. 6) --
    checked here as a direction, not a specific magnitude."""
    system = plano_convex_singlet(focal_length_mm=100.0)
    z_paraxial = _focus_at_height(system, height=1e-4)
    aperture = system.elements[0].surface.semi_diameter
    z_marginal = _focus_at_height(system, height=aperture)
    assert z_marginal < z_paraxial


def test_chromatic_aberration_blue_focuses_shorter_than_red():
    """Longitudinal chromatic aberration: blue (F-line) light focuses
    closer to the lens than red (C-line) light for a normal-dispersion
    glass (N-BK7), because n(F) > n(C) (test_materials.py) and a positive
    lens's focal length shortens as index increases."""
    system = plano_convex_singlet(focal_length_mm=100.0)
    z_blue = _focus_at_height(system, height=1e-4, wavelength_um=FRAUNHOFER_F_UM)
    z_red = _focus_at_height(system, height=1e-4, wavelength_um=FRAUNHOFER_C_UM)
    assert z_blue < z_red


def test_parabola_has_zero_on_axis_spherical_aberration():
    """A parabolic mirror's defining property: every on-axis parallel ray,
    at any (nonzero) aperture height, reflects to exactly the same focus --
    exact geometry, no small-angle assumption, so a tight tolerance is
    appropriate (unlike the singlet tests above). Height 0 (the ray along
    the axis itself) is excluded: it reflects straight back along the
    axis, which axis_crossing_z cannot meaningfully evaluate (the ray IS
    the axis), not a failure of the parabola property."""
    telescope = newtonian_telescope(aperture_mm=200.0, focal_ratio=5.0)
    aperture = telescope.aperture_mm / 2.0
    heights = [0.2 * aperture, 0.4 * aperture, 0.6 * aperture, 0.8 * aperture, aperture]
    fan = trace_heights(telescope.system, field_angle=0.0,
                         wavelengths_um=[FRAUNHOFER_D_UM], heights=heights)
    crossings = []
    for r in fan[FRAUNHOFER_D_UM]:
        assert not r.vignetted
        crossings.append(axis_crossing_z(r.path[-1], r.final_direction))
    assert max(crossings) - min(crossings) < 1e-6


def test_parabola_off_axis_blur_grows_with_field_angle():
    """A parabola has zero spherical aberration everywhere (previous test),
    so any growing blur at nonzero field angle is coma/astigmatism, not
    spherical aberration -- the classic Newtonian telescope tradeoff.
    Checked as growing image spread at the focal plane, not decomposed
    into individual Seidel terms (out of v1 scope, DESIGN.md section 2).

    Ray heights are inset to 90% of the full aperture: at nonzero field
    angle, a ray started exactly at the aperture edge lands right on the
    clear-aperture boundary at the vertex plane (by construction of
    trace_heights' back-projection), which is fragile to floating-point
    vignetting right at the edge -- not a real physical effect, so it's
    avoided here rather than worked around with a tolerance."""
    telescope = newtonian_telescope(aperture_mm=200.0, focal_ratio=5.0)
    aperture = telescope.aperture_mm / 2.0
    heights = [-0.9 * aperture, -0.45 * aperture, 0.0, 0.45 * aperture, 0.9 * aperture]

    def spot_spread(field_angle):
        fan = trace_heights(telescope.system, field_angle=field_angle,
                             wavelengths_um=[FRAUNHOFER_D_UM], heights=heights)
        ys = []
        for r in fan[FRAUNHOFER_D_UM]:
            assert not r.vignetted
            point = point_at_z(r.path[-1], r.final_direction, -telescope.focal_length_mm)
            ys.append(point[1])
        return max(ys) - min(ys)

    spread_0 = spot_spread(0.0)
    spread_1 = spot_spread(math.radians(0.5))
    spread_2 = spot_spread(math.radians(1.0))

    assert spread_0 < 1e-6  # on-axis: a true point image (previous test)
    assert spread_1 > spread_0
    assert spread_2 > spread_1
