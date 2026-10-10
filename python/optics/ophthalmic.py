"""Ophthalmic optics: spectacle lenses as worn, including progressive
(Gleitsicht) lenses.

What this module computes: for a gaze direction through the lens, the
*local refractive effect at the eye* -- sphere, cylinder and axis -- the way
ophthalmic "as-worn" power maps are defined, by ray tracing through the real
lens geometry (oblique incidence, thickness, vertex distance, finite object
distance), not by reading the surface power off the design.

Method. The eye rotates about its center of rotation C. Equivalent and
simpler: keep the eye fixed on the +z axis (light travels +z, the pupil sits
on the axis between lens and C) and rotate the *lens* about C by the inverse
gaze rotation (`rotated_system`). A small bundle of rays from the object
point (or collimated, for an object at infinity) is aimed through points of a
circular eye pupil (ray aiming, wavefront._aim_through_stop). At the pupil
plane the transverse ray direction varies linearly with position,

    D_perp(r) - D_perp(r_chief) ~= M (r - r_chief),

and M is the wavefront curvature matrix: vergence V = -M (1000 * M for
diopters with r in mm). The lens-induced change is V - V0, with V0 = -1000/s
the vergence the bare object produces at distance s. The symmetric matrix
decomposes into mean sphere S = (l1 + l2)/2 and cylinder |l1 - l2| (diopters,
l1,2 = eigenvalues, orientation of the max-power meridian from the eigenvector). Vergence is evaluated at the
pupil plane, i.e. including the lens-to-eye propagation.

Eye geometry defaults (millimeters; typical textbook values, not an
individual eye): back vertex of the lens to the corneal apex 13, corneal apex
to the center of rotation 13.5, corneal apex to the pupil 3.0 -- so the pupil
is 10.5 mm in front of C and 16 mm behind the lens.

Gaze angles: phi (horizontal, + toward +x), theta (vertical, + up = +y); the
primary gaze (0, 0) looks along -z. The meridian orientation is reported in the
frame produced by a minimal rotation of the eye about C (not a torsion-
corrected TABO frame), so trust the magnitudes (S, C) and treat the axis as
indicative.

Not modeled: the eye's own optics (no retina/PSF yet), accommodation,
dispersion for constant-index plastics (pass a SellmeierGlass as `glass` to
get it), pupil-size-dependent higher-order terms (the fit is the local
second-order wavefront over `pupil_radius_mm`).
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from .raytrace import OpticalSystem, SurfaceElement, effective_focal_length, trace_bundle
from .surfaces import GridSurface, PlaneSurface, SphericalSurface
from .wavefront import _aim_through_stop, _basis

GOLDEN_WAVELENGTH_UM = 0.5876


@dataclass
class EyeModel:
    """Reference geometry of the eye behind the lens (mm along the axis)."""

    back_vertex_to_cornea: float = 13.0
    cornea_to_rotation_center: float = 13.5
    cornea_to_pupil: float = 3.0
    pupil_radius_mm: float = 1.5     # radius of the sampled pupil patch

    def pupil_z(self, back_vertex_z: float) -> float:
        return back_vertex_z + self.back_vertex_to_cornea + self.cornea_to_pupil

    def center_z(self, back_vertex_z: float) -> float:
        return back_vertex_z + self.back_vertex_to_cornea + self.cornea_to_rotation_center


# --- geometry: rotate a lens about the eye's center of rotation -------------

def _rotation_taking(u, target=(0.0, 0.0, 1.0)):
    """Minimal rotation matrix R with R u = target (unit vectors)."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    t = np.asarray(target, float)
    v = np.cross(u, t)
    c = float(u @ t)
    if np.linalg.norm(v) < 1e-14:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def gaze_vector(phi: float, theta: float):
    """Unit vector from the eye toward the fixated object (lens frame)."""
    return np.array([math.sin(phi) * math.cos(theta), math.sin(theta), -math.cos(phi) * math.cos(theta)])


def rotated_system(system: OpticalSystem, rotation, center) -> OpticalSystem:
    """Copy of `system` with every surface rotated about `center` by the
    (3, 3) matrix `rotation` (applied to positions and orientations). Surface
    vertices become general 3D points (decenter xy + vertex_z)."""
    center = np.asarray(center, float)
    elements = []
    for el in system.elements:
        s = el.surface
        v = rotation @ (s.vertex - center) + center
        new = replace(s, decenter=(float(v[0]), float(v[1])), vertex_z=float(v[2]),
                      rotation_override=rotation @ s.rotation)
        elements.append(replace(el, surface=new))
    return OpticalSystem(elements=elements, initial_medium=system.initial_medium)


# --- local power ---------------------------------------------------------

@dataclass
class LocalPower:
    sphere: float        # mean sphere of the lens-induced vergence, diopters
    cylinder: float      # |l1 - l2|, diopters (unwanted astigmatism for a progressive)
    axis_deg: float      # orientation of the max-power meridian in the rotated eye frame, degrees [0, 180)
    matrix: np.ndarray   # (2, 2) lens-induced vergence matrix, diopters
    valid: bool = True


_NAN = LocalPower(float("nan"), float("nan"), float("nan"), np.full((2, 2), np.nan), False)


def _pupil_samples(radius, n_rings=3, n_arms=12):
    pts = [[0.0, 0.0]]
    for i in range(1, n_rings + 1):
        for k in range(n_arms):
            a = 2 * math.pi * (k + 0.5 * (i % 2)) / n_arms
            pts.append([radius * i / n_rings * math.cos(a), radius * i / n_rings * math.sin(a)])
    return np.array(pts)


def local_power(lens: OpticalSystem, phi: float = 0.0, theta: float = 0.0,
                object_distance_mm: float = None, eye: EyeModel = None,
                wavelength_um: float = GOLDEN_WAVELENGTH_UM) -> LocalPower:
    """As-worn local power of `lens` for the eye looking along (phi, theta)
    at an object `object_distance_mm` from the eye pupil (None = infinity).
    See the module docstring for the definition."""
    eye = eye or EyeModel()
    back_z = lens.elements[-1].surface.vertex_z
    pupil_z, center_z = eye.pupil_z(back_z), eye.center_z(back_z)
    center = np.array([0.0, 0.0, center_z])

    u = -gaze_vector(phi, theta)                         # light direction toward the eye
    rot = _rotation_taking(u)
    system = rotated_system(lens, rot, center)
    stop = SurfaceElement(PlaneSurface(vertex_z=pupil_z, semi_diameter=10.0 * eye.pupil_radius_mm),
                          passthrough=True)
    system = OpticalSystem(system.elements + [stop], system.initial_medium,
                           stop_index=len(system.elements))

    obj = None
    if object_distance_mm is not None:
        obj = np.array([0.0, 0.0, pupil_z - object_distance_mm])
    xy = _pupil_samples(eye.pupil_radius_mm)
    origins, dirs = _aim_through_stop(system, wavelength_um, xy, np.array([0.0, 0.0, 1.0]), obj)
    res = trace_bundle(origins, dirs, wavelength_um, system)
    if not res.valid.all():
        return _NAN

    c_dir = res.final_dir[0]
    # positions and directions projected onto the plane perpendicular to the
    # chief ray (the wavefront's tangent plane): the chief ray leaves the lens
    # prismatically deflected, so the pupil plane is slightly oblique to it
    e1, e2 = _basis(c_dir)
    basis = np.stack([e1, e2], axis=1)
    dr = (res.final_point - res.final_point[0]) @ basis
    dperp = (res.final_dir - c_dir) @ basis
    m, *_ = np.linalg.lstsq(dr[1:], dperp[1:], rcond=None)      # dperp ~= dr @ m
    vergence = -1000.0 * m.T                                    # diopters (r in mm)
    v0 = 0.0 if object_distance_mm is None else -1000.0 / object_distance_mm
    delta = 0.5 * (vergence + vergence.T) - v0 * np.eye(2)
    evals, evecs = np.linalg.eigh(delta)
    l_min, l_max = evals
    axis = math.degrees(math.atan2(evecs[1, 1], evecs[0, 1])) % 180.0   # steepest (max-power) meridian
    return LocalPower(sphere=float(0.5 * (l_min + l_max)), cylinder=float(l_max - l_min),
                      axis_deg=float(axis), matrix=delta)


def power_map(lens: OpticalSystem, phis, thetas, object_distance_mm=None, eye: EyeModel = None,
              wavelength_um: float = GOLDEN_WAVELENGTH_UM):
    """Grid of local power over gaze angles (radians). Returns (sphere,
    cylinder) arrays of shape (len(thetas), len(phis)), NaN where the gaze
    ray misses the lens. `object_distance_mm` may be a float, None, or a
    callable theta -> distance (e.g. far above, near below)."""
    sphere = np.full((len(thetas), len(phis)), np.nan)
    cyl = np.full_like(sphere, np.nan)
    for i, th in enumerate(thetas):
        dist = object_distance_mm(th) if callable(object_distance_mm) else object_distance_mm
        for j, ph in enumerate(phis):
            lp = local_power(lens, ph, th, dist, eye, wavelength_um)
            sphere[i, j], cyl[i, j] = lp.sphere, lp.cylinder
    return sphere, cyl


# --- progressive surface model ------------------------------------------

def _quintic_step(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def progressive_surface(base_power_d: float, add_d: float, refractive_index: float,
                        semi_diameter: float = 32.0, corridor_start_y: float = 4.0,
                        corridor_length: float = 16.0, grid_step: float = 0.25) -> GridSurface:
    """A simplified progressive-addition front surface (convex toward the
    object): surface power rises smoothly by `add_d` diopters along the
    vertical meridian from the far zone (y >= corridor_start_y) to the near
    zone (y <= corridor_start_y - corridor_length), with a quintic profile.

    Construction: sag z(x, y) = Z(y) + c(y) x^2 / 2, with curvature
    c(y) = (P0 + add * S(y)) / ((n - 1) * 1000) [1/mm] and Z'' = c, Z(0) =
    Z'(0) = 0. Along x = 0 the surface is umbilic (equal curvatures), and
    laterally the cylinder grows as 2 |c'(y) x| (z_xy = c'(y) x) -- the
    unavoidable "Minkwitz" astigmatism of any progressive. This is a clean,
    exactly specified teaching/evaluation surface with the right physics,
    NOT an optimized commercial design (no distortion/astigmatism balancing).

    Sampled on a (y, x) grid and interpolated with a bicubic spline."""
    n_minus_1 = refractive_index - 1.0
    half = semi_diameter + 2.0
    ys = np.arange(-half, half + grid_step, grid_step)
    xs = ys.copy()

    def curvature(y):
        s = _quintic_step((corridor_start_y - y) / corridor_length)
        return (base_power_d + add_d * s) / (n_minus_1 * 1000.0)

    # Z(y): double integral of c(y) from y = 0, both directions
    fine = np.arange(-half, half + 1e-3, 1e-3)
    c_fine = curvature(fine)
    i0 = int(round(half / 1e-3))
    slope = np.concatenate([[0.0], np.cumsum(0.5 * (c_fine[1:] + c_fine[:-1]) * 1e-3)])
    slope -= slope[i0]
    zfine = np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * 1e-3)])
    zfine -= zfine[i0]
    z_y = np.interp(ys, fine, zfine)
    grid = z_y[:, None] + 0.5 * curvature(ys)[:, None] * xs[None, :] ** 2
    surf = GridSurface(vertex_z=0.0, semi_diameter=semi_diameter, x_grid=xs, y_grid=ys, z_grid=grid)
    surf.base_power_d, surf.add_d, surf.refractive_index = base_power_d, add_d, refractive_index
    surf.corridor_start_y, surf.corridor_length = corridor_start_y, corridor_length
    surf.curvature = curvature
    return surf


def progressive_lens(distance_power_d: float, add_d: float, refractive_index: float = 1.6,
                     base_curve_d: float = 4.0, center_thickness_mm: float = 2.5,
                     semi_diameter: float = 32.0, corridor_start_y: float = 4.0,
                     corridor_length: float = 16.0) -> OpticalSystem:
    """Progressive spectacle lens: progressive front surface (see
    progressive_surface; far-zone power `base_curve_d`) and a spherical back
    surface whose radius is solved with the ray tracer so the back vertex
    power at the fitting point of the optical center (primary gaze, object at
    infinity, y = 0 of the lens) equals `distance_power_d` diopters. Constant
    refractive index (no dispersion)."""
    front = progressive_surface(base_curve_d, add_d, refractive_index, semi_diameter,
                                corridor_start_y, corridor_length)

    def build(back_radius):
        back = SphericalSurface(vertex_z=center_thickness_mm, semi_diameter=semi_diameter, radius=back_radius)
        return OpticalSystem([SurfaceElement(front, False, refractive_index),
                              SurfaceElement(back, False, 1.0)])

    # back-vertex power as a function of back radius; solve by secant (monotonic)
    def bfl_power(back_radius):
        lens = build(back_radius)
        # far-zone behavior: trace a near-axis ray through the far-zone point, height above the corridor start
        return 1000.0 / _back_focal_length(lens, y_height=corridor_start_y)

    r_a, r_b = 300.0, 150.0
    p_a, p_b = bfl_power(r_a), bfl_power(r_b)
    for _ in range(40):
        r_c = r_b + (distance_power_d - p_b) * (r_b - r_a) / (p_b - p_a)
        r_a, p_a, r_b, p_b = r_b, p_b, r_c, bfl_power(r_c)
        if abs(p_b - distance_power_d) < 1e-6:
            break
    return build(r_b)


def _back_focal_length(lens: OpticalSystem, y_height: float, delta: float = 0.05) -> float:
    """Distance from the back vertex to the focus of a thin collimated bundle
    near height y_height (differential, so sphere + cylinder average):
    mean of tangential and sagittal back focal lengths from a tiny cross of rays."""
    back_z = lens.elements[-1].surface.vertex_z
    pts = [[0.0, y_height], [delta, y_height], [-delta, y_height], [0.0, y_height + delta], [0.0, y_height - delta]]
    o = np.array([[x, y, -20.0] for x, y in pts])
    d = np.tile([0.0, 0.0, 1.0], (len(o), 1))
    res = trace_bundle(o, d, GOLDEN_WAVELENGTH_UM, lens)
    if not res.valid.all():
        raise ValueError("probe rays missed the lens")
    p, dd = res.final_point, res.final_dir
    # vergence matrix from the cross: dperp/dr
    m = np.zeros((2, 2))
    m[0, 0] = (dd[1, 0] - dd[2, 0]) / (p[1, 0] - p[2, 0])
    m[1, 1] = (dd[3, 1] - dd[4, 1]) / (p[3, 1] - p[4, 1])
    power_per_mm = -0.5 * (m[0, 0] + m[1, 1])        # converging -> positive 1/mm
    return 1.0 / power_per_mm + (p[0, 2] - back_z)   # focus distance from the ray end point, shifted to the back vertex
