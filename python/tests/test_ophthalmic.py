"""Ophthalmic as-worn power (ophthalmic.py) and the freeform surfaces behind
progressive lenses.

Independent references:
* paraxial vergence of a spherical lens at the pupil plane, 1/(BFL - d);
* Coddington's equations (tangential / sagittal refraction at oblique
  incidence, surface by surface along the chief ray) for the as-worn power of
  a spherical lens at oblique gaze and finite object distance -- a
  completely different calculation from the wavefront-Jacobian fit used in
  local_power;
* freeform sag/derivatives vs. conic/analytic surfaces; Minkwitz relation for
  the progressive surface; mirror symmetry of the lens.
"""

import math

import numpy as np

from optics.ophthalmic import (EyeModel, _back_focal_length, _rotation_taking, gaze_vector, local_power,
                               progressive_lens, progressive_surface, rotated_system)
from optics.raytrace import OpticalSystem, SurfaceElement, trace_bundle
from optics.surfaces import GridSurface, ParabolicSurface, PlaneSurface, PolynomialSurface, SphericalSurface
from optics.wavefront import _aim_through_stop

N_LENS = 1.6
WL = 0.5876


def spherical_lens(power_front_d=4.0, thickness=2.5, semi=32.0):
    front = SphericalSurface(0.0, semi, radius=(N_LENS - 1.0) / power_front_d * 1000.0)
    back = PlaneSurface(thickness, semi)
    return OpticalSystem([SurfaceElement(front, False, N_LENS), SurfaceElement(back, False, 1.0)])


# --- freeform surfaces --------------------------------------------------

def test_polynomial_and_grid_surfaces_reproduce_conics_exactly():
    o = np.array([[1.0, 2.0, -5], [3, -4, -5], [0, 0, -5], [-6, 2, -5]])
    d = np.array([[0.01, 0.02, 1], [0, 0.05, 1], [0, 0, 1], [0.1, 0, 1]], float)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ref = SphericalSurface(0, 10, radius=50.0).intersect(o, d)
    got = PolynomialSurface(0, 10, radius=50.0).intersect(o, d)
    assert np.allclose(ref[0], got[0], atol=1e-12, equal_nan=True)
    assert np.allclose(ref[2], got[2], atol=1e-12, equal_nan=True)
    xs = np.linspace(-12, 12, 97)
    xx, yy = np.meshgrid(xs, xs)
    par = ParabolicSurface(0, 10, radius=50.0).intersect(o, d)
    grd = GridSurface(0, 10, x_grid=xs, y_grid=xs, z_grid=(xx ** 2 + yy ** 2) / 100.0).intersect(o, d)
    assert np.allclose(par[0], grd[0], atol=1e-9, equal_nan=True)


def test_polynomial_gradient_matches_finite_differences():
    s = PolynomialSurface(0, 10, radius=80.0, conic_constant=-0.5, coefficients={(2, 1): 1e-4, (0, 3): -2e-5, (4, 0): 1e-7})
    x, y, h = np.array([1.3, -2.0]), np.array([0.7, 3.1]), 1e-6
    gx, gy = s.sag_gradient(x, y)
    assert np.allclose(gx, (s.sag(x + h, y) - s.sag(x - h, y)) / (2 * h), atol=1e-8)
    assert np.allclose(gy, (s.sag(x, y + h) - s.sag(x, y - h)) / (2 * h), atol=1e-8)


def test_freeform_intersection_is_on_the_surface_with_correct_normal():
    s = progressive_surface(4.0, 2.0, N_LENS)
    rng = np.random.default_rng(3)
    o = np.column_stack([rng.uniform(-20, 20, 50), rng.uniform(-20, 20, 50), np.full(50, -10.0)])
    d = np.column_stack([rng.uniform(-0.2, 0.2, 50), rng.uniform(-0.2, 0.2, 50), np.ones(50)])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    t, p, n = s.intersect(o, d)
    assert np.isfinite(t).all()
    assert np.max(np.abs(p[:, 2] - s.sag(p[:, 0], p[:, 1]))) < 1e-9
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    zx, zy = s.sag_gradient(p[:, 0], p[:, 1])
    tangent_x = np.stack([np.ones(50), np.zeros(50), zx], axis=1)
    assert np.max(np.abs(np.sum(n * tangent_x, axis=1))) < 1e-9


def test_progressive_surface_power_profile_and_minkwitz_astigmatism():
    """Along x = 0: surface power rises from the base to base + add through the
    corridor; laterally the cylinder grows as 2 |c'(y) x| (Minkwitz)."""
    base, add = 4.0, 2.0
    s = progressive_surface(base, add, N_LENS)
    to_d = (N_LENS - 1.0) * 1000.0
    h = 0.05

    def hessian(x, y):
        zxx = (s.sag(x + h, y) - 2 * s.sag(x, y) + s.sag(x - h, y)) / h ** 2
        zyy = (s.sag(x, y + h) - 2 * s.sag(x, y) + s.sag(x, y - h)) / h ** 2
        zxy = (s.sag(x + h, y + h) - s.sag(x + h, y - h) - s.sag(x - h, y + h) + s.sag(x - h, y - h)) / (4 * h * h)
        return zxx, zyy, zxy

    assert abs(to_d * hessian(0.0, 10.0)[1] - base) < 0.02                 # far zone
    assert abs(to_d * hessian(0.0, -14.0)[1] - (base + add)) < 0.02        # near zone
    for y in (4.0, -4.0, -12.0):                                           # umbilic on the meridian
        zxx, zyy, _ = hessian(0.0, y)
        assert abs(to_d * (zxx - zyy)) < 0.05 or y == -4.0 and abs(to_d * (zxx - zyy)) < 0.2
    x, y = 8.0, -4.0                                                       # mid-corridor, off axis
    zxx, zyy, zxy = hessian(x, y)
    surface_astig = to_d * math.hypot(zxx - zyy, 2 * zxy)
    dc = (s.curvature(y + 0.01) - s.curvature(y - 0.01)) / 0.02
    assert abs(surface_astig / (2 * to_d * abs(dc * x)) - 1.0) < 0.1


# --- as-worn power --------------------------------------------------------

def test_central_power_of_spherical_lens_matches_paraxial_vergence():
    lens = spherical_lens()
    eye = EyeModel()
    pupil_dist = eye.back_vertex_to_cornea + eye.cornea_to_pupil
    bfl = _back_focal_length(lens, 0.0)
    lp = local_power(lens)
    assert abs(lp.sphere - 1000.0 / (bfl - pupil_dist)) < 0.01
    assert lp.cylinder < 1e-6


def _coddington(lens, phi, theta, object_distance_mm=None):
    """Tangential/sagittal as-worn vergences at the pupil (diopters, lens
    induced) from Coddington's equations along the aimed chief ray, for a
    lens = [spherical front, plane back]."""
    eye = EyeModel()
    back_z = lens.elements[-1].surface.vertex_z
    pupil_z, center_z = eye.pupil_z(back_z), eye.center_z(back_z)
    rot = _rotation_taking(-gaze_vector(phi, theta))
    sysr = rotated_system(lens, rot, np.array([0, 0, center_z]))
    full = OpticalSystem(sysr.elements + [SurfaceElement(PlaneSurface(vertex_z=pupil_z, semi_diameter=10.0),
                                                         passthrough=True)], stop_index=2)
    obj = None if object_distance_mm is None else np.array([0.0, 0.0, pupil_z - object_distance_mm])
    o, d = _aim_through_stop(full, WL, np.array([[0.0, 0.0]]), np.array([0, 0, 1.0]), obj)
    res = trace_bundle(o, d, WL, full)
    p = [res.points[i, 0] for i in range(4)]
    d0 = d[0] / np.linalg.norm(d[0])

    s1, s2 = sysr.elements[0].surface, sysr.elements[1].surface
    r1 = 1.0 / s1._c_k()[0]
    center1 = s1.vertex + r1 * (s1.rotation @ np.array([0, 0, 1.0]))
    n1v = (p[1] - center1) / abs(r1)
    ci1 = abs(d0 @ n1v)
    cip1 = math.sqrt(1 - (math.sqrt(1 - ci1 ** 2) / N_LENS) ** 2)
    glass_dir = (p[2] - p[1]) / np.linalg.norm(p[2] - p[1])
    n2v = s2.rotation @ np.array([0, 0, 1.0])
    ci2 = abs(glass_dir @ n2v)
    cip2 = math.sqrt(1 - (N_LENS * math.sqrt(1 - ci2 ** 2)) ** 2)

    v_in = 0.0 if obj is None else -1.0 / np.linalg.norm(p[1] - obj)     # 1/mm, n = 1
    # surface 1
    pow1 = (N_LENS * cip1 - ci1) / r1
    vt = (v_in * ci1 ** 2 + pow1) / cip1 ** 2
    vs = v_in + pow1
    # transfer through the glass (vergence in n/t form)
    seg = np.linalg.norm(p[2] - p[1])
    vt, vs = [1.0 / (1.0 / v - seg / N_LENS) for v in (vt, vs)]
    # surface 2 (plane): only obliquity acts on the tangential vergence
    vt = vt * ci2 ** 2 / cip2 ** 2
    # to the pupil plane through air
    air = np.linalg.norm(p[3] - p[2])
    vt, vs = [1.0 / (1.0 / v - air) for v in (vt, vs)]
    v0 = 0.0 if obj is None else -1.0 / object_distance_mm
    return 1000.0 * (vt - v0), 1000.0 * (vs - v0)


def test_oblique_power_matches_coddington():
    lens = spherical_lens()
    for deg in (0, 10, 20, 30):
        for dist in (None, 500.0):
            t, s = _coddington(lens, math.radians(deg), 0.0, dist)
            lp = local_power(lens, math.radians(deg), 0.0, dist)
            lo, hi = sorted((t, s))
            ev = np.linalg.eigvalsh(lp.matrix)
            assert abs(ev[0] - lo) < 0.03 and abs(ev[1] - hi) < 0.03, (deg, dist, ev, (t, s))


def test_lens_power_map_is_mirror_symmetric_and_vertical_gaze_matches_horizontal_for_spheres():
    lens = spherical_lens()
    a, b = local_power(lens, math.radians(15)), local_power(lens, -math.radians(15))
    assert abs(a.sphere - b.sphere) < 1e-6 and abs(a.cylinder - b.cylinder) < 1e-6
    c = local_power(lens, 0.0, math.radians(15))          # rotationally symmetric lens
    assert abs(a.sphere - c.sphere) < 1e-4 and abs(a.cylinder - c.cylinder) < 1e-4


# --- progressive lens as worn ------------------------------------------

def test_progressive_lens_hits_requested_distance_power():
    lens = progressive_lens(distance_power_d=3.0, add_d=2.0, base_curve_d=4.0)
    far_y = lens.elements[0].surface.corridor_start_y
    assert abs(1000.0 / _back_focal_length(lens, far_y) - 3.0) < 1e-3


def test_progressive_addition_and_unwanted_astigmatism_as_worn():
    """Against a spherical lens with the same far-zone front curve and back
    surface: gazing down the corridor adds ~ the addition (plus the vertex /
    oblique effects that the spherical reference shares), and a lateral gaze
    in the progression zone produces strong unwanted astigmatism that the
    spherical lens does not have; the far zone is clean."""
    add = 2.0
    prog = progressive_lens(3.0, add, base_curve_d=4.0)
    surf = prog.elements[0].surface
    sph_front = SphericalSurface(0.0, 32.0, radius=(N_LENS - 1.0) / 4.0 * 1000.0)
    ref = OpticalSystem([SurfaceElement(sph_front, False, N_LENS), prog.elements[1]])
    center_dist = EyeModel().back_vertex_to_cornea + EyeModel().cornea_to_rotation_center
    back_z = prog.elements[-1].surface.vertex_z

    def gaze_to(x, y):          # gaze angles whose chief ray crosses the lens near (x, y) mm
        z = back_z + center_dist
        return math.atan2(x, z), math.atan2(y, z)

    ph, th = gaze_to(0.0, -12.0)                    # bottom of the corridor: near zone
    near, near_ref = local_power(prog, ph, th), local_power(ref, ph, th)
    assert 0.8 * add < near.sphere - near_ref.sphere < 1.3 * add
    assert near.cylinder < near_ref.cylinder + 0.5   # corridor center stays clean

    ph, th = gaze_to(0.0, 10.0)                     # far zone
    far, far_ref = local_power(prog, ph, th), local_power(ref, ph, th)
    assert abs(far.sphere - far_ref.sphere) < 0.15
    assert abs(far.cylinder - far_ref.cylinder) < 0.15

    ph, th = gaze_to(9.0, -4.0)                     # side of the progression zone
    side, side_ref = local_power(prog, ph, th), local_power(ref, ph, th)
    assert side.cylinder - side_ref.cylinder > 1.5   # Minkwitz astigmatism
    # grows with distance from the corridor
    ph2, th2 = gaze_to(15.0, -4.0)
    assert local_power(prog, ph2, th2).cylinder > side.cylinder


def test_progressive_lens_is_mirror_symmetric():
    prog = progressive_lens(3.0, 2.0)
    a = local_power(prog, math.radians(15), math.radians(-8))
    b = local_power(prog, -math.radians(15), math.radians(-8))
    assert abs(a.sphere - b.sphere) < 2e-3 and abs(a.cylinder - b.cylinder) < 2e-3
