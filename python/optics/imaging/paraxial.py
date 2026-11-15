"""First-order (paraxial) optics of a rotationally symmetric sequential
system: the ynu ray trace.

A paraxial ray is (y, nu): height y at a surface and reduced slope nu =
n * u (n the index after the surface, u the slope dy/dz). Per surface j with
vertex curvature c_j (the asphere polynomial has no paraxial effect), index
n before and n' after:

    refraction:  nu' = nu - y * phi_j,   phi_j = (n' - n) * c_j
    transfer:    y_next = y + t_j * nu' / n'

These two rules are the whole of Gaussian optics (Welford, "Aberrations of
Optical Systems", ch. 2; Smith, "Modern Optical Engineering", ch. 3). From
them:

* EFL = -y1 / nu_last for an incoming parallel ray (nu = 0) at height y1.
* BFL (last vertex to the rear focal point) = -y_last * n_last / nu_last.
* The entrance pupil is the image of the stop through the surfaces in front
  of it; the exit pupil the image through the surfaces behind it. Both are
  found here by tracing a pair of rays from a point (axis / stop edge) and
  intersecting them, which needs no special-case formula.

Sign conventions match the rest of the package: +z is the propagation
direction, R > 0 means the center of curvature lies at +z, distances are mm.

`ParaxialSystem` holds per-surface arrays: c[j] (1/mm), t[j] (distance from
surface j to j+1; the last entry is the distance to the image plane) and
n[j] (index after surface j at the chosen wavelength); n0 is the object-space
index.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ParaxialSystem:
    c: np.ndarray        # (M,) vertex curvatures
    t: np.ndarray        # (M,) axial distance after surface j (last: to image plane)
    n: np.ndarray        # (M,) index after surface j
    n0: float = 1.0      # object-space index
    stop: int = None     # index of the aperture-stop surface

    def __post_init__(self):
        self.c = np.asarray(self.c, float)
        self.t = np.asarray(self.t, float)
        self.n = np.asarray(self.n, float)

    @property
    def vertices(self) -> np.ndarray:
        """z of every vertex (first surface at z = 0)."""
        return np.concatenate([[0.0], np.cumsum(self.t[:-1])])

    @property
    def image_z(self) -> float:
        return float(np.sum(self.t))

    def index_before(self, j: int) -> float:
        return self.n0 if j == 0 else float(self.n[j - 1])


def trace(ps: ParaxialSystem, y0: float, nu0: float, start: int = 0, stop: int = None):
    """ynu trace from surface `start` (ray given just *before* it as (y, nu))
    through surface `stop`-1. Returns arrays y[j] (height at each surface
    traced) and nu[j] (reduced slope after it)."""
    stop = len(ps.c) if stop is None else stop
    ys, nus = [], []
    y, nu = y0, nu0
    for j in range(start, stop):
        phi = (ps.n[j] - ps.index_before(j)) * ps.c[j]
        nu = nu - y * phi
        ys.append(y)
        nus.append(nu)
        if j < stop - 1:
            y = y + ps.t[j] * nu / ps.n[j]
    return np.array(ys), np.array(nus)


def _system_abcd(ps: ParaxialSystem, start: int, stop: int):
    """2x2 matrix mapping (y, nu) just before surface `start` to (y, nu)
    just after surface `stop`-1 (heights at those two vertices)."""
    m = np.eye(2)
    for j in range(start, stop):
        phi = (ps.n[j] - ps.index_before(j)) * ps.c[j]
        m = np.array([[1.0, 0.0], [-phi, 1.0]]) @ m
        if j < stop - 1:
            m = np.array([[1.0, ps.t[j] / ps.n[j]], [0.0, 1.0]]) @ m
    return m


@dataclass
class FirstOrder:
    efl: float
    bfl: float                # last vertex -> rear focal point
    ffl: float                # front focal point -> first vertex (positive if F is in front)
    principal_front_z: float  # z of front principal plane (first vertex = 0)
    principal_rear_z: float
    image_distance: float     # last vertex -> paraxial image of the object (finite or inf)
    magnification: float      # lateral magnification (0 for an object at infinity)
    entrance_pupil_z: float   # z of the entrance pupil (first vertex = 0)
    entrance_pupil_radius: float
    exit_pupil_z: float       # z of the exit pupil
    exit_pupil_radius: float
    f_number: float           # EFL / entrance-pupil diameter (infinity F/#)
    working_f_number: float   # 1 / (2 n' |u'|) for the marginal ray at this conjugate
    stop_to_ep_scale: float   # entrance-pupil height per unit stop height (signed: < 0 = inverted)


def _stop_matrix_front(ps: ParaxialSystem):
    """ABCD from the first vertex (just before surface 0) to the stop vertex
    (just before the stop surface's own refraction, which is a plane)."""
    k = ps.stop
    m = _system_abcd(ps, 0, k) if k > 0 else np.eye(2)
    if k > 0:   # transfer from surface k-1 to the stop
        m = np.array([[1.0, ps.t[k - 1] / ps.n[k - 1]], [0.0, 1.0]]) @ m
    return m


def entrance_pupil(ps: ParaxialSystem, stop_radius: float):
    """(z, radius) of the entrance pupil. A ray leaving an object-space point
    on the axis at z_e (relative to the first vertex) with reduced slope nu
    reaches the stop at y_s = (-A z_e / n0 + B) nu; it is the pupil center
    when y_s = 0, i.e. z_e = n0 B / A. A ray parallel to the axis at height h
    reaches the stop at A h, so the pupil radius is stop_radius / |A|."""
    m = _stop_matrix_front(ps)
    a, b = m[0]
    z_ep = ps.n0 * b / a
    return z_ep, stop_radius / abs(a), 1.0 / a


def exit_pupil(ps: ParaxialSystem, stop_radius: float):
    """(z, radius) of the exit pupil: the image of the stop through the
    surfaces after it. Rays start at the stop (axis point and edge point)
    and are intersected in image space."""
    k = ps.stop
    z_stop = ps.vertices[k]
    m = _system_abcd(ps, k, len(ps.c))
    n_last = ps.n[-1]
    z_last = ps.vertices[-1]

    def image_of(y_obj):
        # two rays from (y_obj, stop plane); index before the stop surface
        pts = []
        for nu in (0.0, 0.01):
            y, nu2 = m @ np.array([y_obj, nu])
            pts.append((y, nu2 / n_last))
        (y1, u1), (y2, u2) = pts
        if abs(u1 - u2) < 1e-15:
            return np.inf, np.inf
        dz = -(y1 - y2) / (u1 - u2)        # where the two rays meet, from the last vertex
        return z_last + dz, y1 + u1 * dz

    z_xp, _ = image_of(0.0)
    z_edge, y_edge = image_of(stop_radius)
    return z_xp, abs(y_edge)


def first_order(ps: ParaxialSystem, stop_radius: float, object_distance: float = None) -> FirstOrder:
    """All Gaussian quantities. object_distance (mm) is measured from the
    object to the first vertex (positive = object in front); None = infinity."""
    m = _system_abcd(ps, 0, len(ps.c))
    a, b = m[0]
    c, d = m[1]
    n_last = ps.n[-1]
    # parallel ray at unit height: (y, nu) after the last surface = (a, c)
    efl = -ps.n0 / c if c != 0 else math.inf          # in object-space-index units
    efl_img = -n_last / c if c != 0 else math.inf
    bfl = -a * n_last / c if c != 0 else math.inf
    # reverse: ray converging to the front focal point leaves parallel
    ffl = -d * ps.n0 / c if c != 0 else math.inf     # first vertex -> F distance, F in front if > 0
    z_last = ps.vertices[-1]
    principal_rear = z_last + bfl - efl_img
    principal_front = -ffl + efl

    if object_distance is None:
        image_distance = bfl
        mag = 0.0
    else:
        s = float(object_distance)
        # ray from the axis object point, nu = n0 * u, u = 1/s (unit height at first vertex)
        y_end, nu_end = m @ np.array([1.0, ps.n0 / s])
        image_distance = -y_end * n_last / nu_end
        # chief-like ray: from object height 1 through the first vertex center
        y_e, nu_e = m @ np.array([0.0, -ps.n0 / s])
        mag = (y_e + image_distance * nu_e / n_last)

    if ps.stop is not None:
        z_ep, r_ep, scale = entrance_pupil(ps, stop_radius)
        z_xp, r_xp = exit_pupil(ps, stop_radius)
    else:
        z_ep, r_ep, scale = 0.0, stop_radius, 1.0
        z_xp, r_xp = np.nan, np.nan
    fno = efl / (2.0 * r_ep)

    # marginal ray from the on-axis object point through the entrance-pupil edge
    if object_distance is None:
        y1, nu1 = r_ep, 0.0
    else:
        s = float(object_distance) + z_ep                  # object -> entrance pupil
        u = r_ep / s
        y1, nu1 = r_ep - u * z_ep, ps.n0 * u            # at the first vertex
    _, nu_out = m @ np.array([y1, nu1])
    wfno = 1.0 / (2.0 * abs(nu_out)) if nu_out else math.inf

    return FirstOrder(efl=efl, bfl=bfl, ffl=ffl, principal_front_z=principal_front,
                      principal_rear_z=principal_rear, image_distance=image_distance,
                      magnification=mag, entrance_pupil_z=z_ep, entrance_pupil_radius=r_ep,
                      exit_pupil_z=z_xp, exit_pupil_radius=r_xp, f_number=fno,
                      working_f_number=wfno, stop_to_ep_scale=scale)


def image_distance(ps: ParaxialSystem, object_distance: float = None) -> float:
    """Last vertex -> paraxial image (fast path used by focus solvers)."""
    m = _system_abcd(ps, 0, len(ps.c))
    if object_distance is None:
        y, nu = m @ np.array([1.0, 0.0])
    else:
        y, nu = m @ np.array([1.0, ps.n0 / float(object_distance)])
    return -y * ps.n[-1] / nu
