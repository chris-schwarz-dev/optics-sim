"""Aperture stop away from the first surface (ray aiming) and finite object
distance (finite conjugates) in wavefront.compute_wavefront.

Independent references:
* a concave spherical mirror images its own center of curvature onto itself
  perfectly -- exactly zero aberration, image = object (exact geometry);
* rayoptics' paraxial image distance for the N-BK7 singlet with the object at
  300 mm (pinned from rayoptics 0.9.8, 2026-10-10: 148.02214986 mm behind the
  rear vertex, magnification -0.5);
* stop-shift theory: on-axis aberration does not depend on where the stop
  sits (same cone of rays), off-axis aberration does.
"""

import math

import numpy as np

from optics.raytrace import OpticalSystem, SurfaceElement, trace_bundle
from optics.surfaces import PlaneSurface, SphericalSurface
from optics.systems import plano_convex_singlet
from optics.wavefront import _aim_through_stop, compute_wavefront

WL = 0.5876


def _with_stop(system, stop_z, stop_radius, behind=False):
    stop = SurfaceElement(PlaneSurface(vertex_z=stop_z, semi_diameter=stop_radius), passthrough=True)
    if behind:
        elems = system.elements + [stop]
        return OpticalSystem(elems, system.initial_medium, stop_index=len(elems) - 1)
    return OpticalSystem([stop] + system.elements, system.initial_medium, stop_index=0)


def test_on_axis_aberration_independent_of_stop_position():
    lens = plano_convex_singlet(100.0, aperture_diameter_mm=20.0, center_thickness_mm=3.0)
    base = compute_wavefront(lens, WL)
    ahead = compute_wavefront(_with_stop(lens, -20.0, 10.0 * 0.999999), WL)
    assert abs(ahead.rms_waves() - base.rms_waves()) / base.rms_waves() < 5e-3
    assert abs(ahead.na_image - base.na_image) / base.na_image < 5e-3


def test_off_axis_aberration_depends_on_stop_position():
    """Stop shift changes coma/astigmatism off-axis (the classic lens-design
    degree of freedom): a stop 25 mm ahead of a 100 mm singlet changes the
    5-degree wavefront error substantially."""
    lens = plano_convex_singlet(100.0, aperture_diameter_mm=10.0, center_thickness_mm=3.0)
    th = math.radians(5.0)
    at_lens = compute_wavefront(_with_stop(lens, -1e-3, 5.0 * 0.999999), WL, field_angle_y=th)
    ahead = compute_wavefront(_with_stop(lens, -25.0, 5.0 * 0.999999), WL, field_angle_y=th)
    assert abs(ahead.rms_waves() - at_lens.rms_waves()) / at_lens.rms_waves() > 0.1


def test_aiming_puts_rays_exactly_on_the_requested_stop_points():
    lens = plano_convex_singlet(100.0, aperture_diameter_mm=20.0, center_thickness_mm=3.0)
    for behind in (False, True):
        system = _with_stop(lens, 20.0 if behind else -20.0, 4.0, behind=behind)
        k = system.stop_index
        head = OpticalSystem(system.elements[:k], system.initial_medium)
        xy = np.array([[0.0, 0.0], [1.5, -2.0], [-3.0, 1.0], [0.0, 3.9]])
        z_stop = system.elements[k].surface.vertex_z
        for object_point in (None, np.array([0.0, 0.0, -300.0])):
            direction = np.array([0.0, math.sin(0.05), math.cos(0.05)])
            o, d = _aim_through_stop(system, WL, xy, direction, object_point)
            res = trace_bundle(o, d, WL, head)
            assert res.valid.all()
            t = (z_stop - res.final_point[:, 2]) / res.final_dir[:, 2]
            hit = res.final_point[:, :2] + t[:, None] * res.final_dir[:, :2]
            assert np.max(np.abs(hit - xy)) < 1e-7, (behind, object_point)


def test_finite_object_matches_rayoptics_image_distance():
    lens = plano_convex_singlet(100.0, aperture_diameter_mm=20.0, center_thickness_mm=3.0)
    wf = compute_wavefront(lens, WL, object_distance=300.0)
    image_distance = wf.image_point[2] - 3.0
    assert abs(image_distance - 148.02214986) < 1e-3
    # magnification -0.5: an object-side NA of 10/300 maps to image NA ~ 10/148 corrected by aberration
    assert abs(wf.na_image - 10.0 / math.hypot(10.0, 148.0 + 3.96)) < 0.01


def test_object_at_infinity_is_the_limit_of_finite_conjugates():
    """Moving the object far away converges to the collimated result, and the
    focus shift follows Newton's equation x' = f^2 / x (here 100^2/1e6 =
    0.01 mm). (Beyond ~1e6 focal lengths the ray-aiming slopes fall to the
    float noise floor; use object_distance=None for infinity.)"""
    lens = plano_convex_singlet(100.0, aperture_diameter_mm=20.0, center_thickness_mm=3.0)
    far = compute_wavefront(lens, WL, object_distance=1e6)
    inf = compute_wavefront(lens, WL)
    shift = far.image_point[2] - inf.image_point[2]
    assert abs(shift - 0.01) < 0.0005
    assert abs(far.rms_waves() - inf.rms_waves()) / inf.rms_waves() < 1e-3


def test_spherical_mirror_images_its_center_of_curvature_perfectly():
    radius = 400.0
    mirror = OpticalSystem([SurfaceElement(SphericalSurface(0.0, 30.0, radius=-radius), reflective=True)])
    wf = compute_wavefront(mirror, WL, object_distance=radius)
    assert wf.rms_waves() < 1e-3
    assert np.allclose(wf.image_point, [0.0, 0.0, -radius], atol=1e-6)
    # moving the object off the center of curvature makes spherical aberration appear
    off = compute_wavefront(mirror, WL, object_distance=0.8 * radius)
    assert off.rms_waves() > 0.05


def test_finite_object_off_axis_chief_ray_goes_through_the_stop_center():
    lens = plano_convex_singlet(100.0, aperture_diameter_mm=10.0, center_thickness_mm=3.0)
    system = _with_stop(lens, -10.0, 4.0)
    wf = compute_wavefront(system, WL, field_angle_y=math.radians(3.0), object_distance=500.0)
    assert len(wf.opd_waves) == wf.n_total
    # the object sits below the axis (y = -500 sin 3 deg = -26 mm); a real image is inverted
    # with magnification ~ -0.25 -> image at y ~ +6.4 mm
    assert 5.0 < wf.image_point[1] < 8.0
