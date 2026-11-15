"""Optical surface geometry: definition and exact ray intersection.

Each surface sits on the shared optical (z) axis at a given vertex position
and is a conic of revolution: sphere (conic constant k=0), parabola (k=-1),
or general conic. Intersection is exact -- solved via the surface's
implicit form, not a small-angle/paraxial linearization.

Implicit conic-of-revolution equation, vertex at the local origin, axis
along z, curvature c = 1/R, conic constant k (derived from the standard
sag formula z = c*r^2 / (1 + sqrt(1-(1+k)*c^2*r^2)) by isolating the
square root and squaring both sides -- self-consistency checked against
the k=0 (sphere: x^2+y^2+(z-R)^2=R^2) and k=-1 (parabola: z=r^2/(2R))
special cases, both of which the formula below reduces to correctly):

    c*(x^2 + y^2 + (1+k)*z^2) - 2*z = 0

Ray-surface intersection substitutes the ray P(t) = O + t*D into this
implicit equation, giving a quadratic A*t^2 + B*t + C = 0 in t. This is
the standard approach used in real ray-tracing software (originating with
Spencer & Murty, "General Ray-Tracing Procedure", J. Opt. Soc. Am. 52,
1962); the coefficients below were independently re-derived from the sag
formula above rather than quoted from memory of that paper.

Convention:
- Local coordinates: surface vertex at local origin, +z is the nominal
  ray propagation direction for that surface.
- Radius of curvature R is signed: positive R means the center of
  curvature is on the +z side of the vertex (surface is convex toward -z,
  i.e. bulges toward the incoming ray for a typical first surface).
- Units: millimeters throughout, unless noted otherwise.

Tilt / decenter (added after v1): every surface may be decentered
(`decenter=(dx, dy)`, mm, transverse shift of the vertex) and tilted
(`tilt_x`, `tilt_y`, radians; rotation about the global x / y axis, applied
as R = Ry(tilt_y) @ Rx(tilt_x) about the vertex). The surface's local frame
is then `p_local = R^T (p - vertex)`; a ray is intersected in that frame and
the hit point / normal are rotated back. Tilting a flat by 45 degrees is how
a Newtonian's folding secondary is modeled (systems.newtonian_telescope).
`aperture_aspect` stretches the clear aperture along the surface's local y
axis (semi-axis = semi_diameter * aspect), so a 45-degree flat can be given
the elliptical outline whose projection onto the beam is a circle.

All intersection code is vectorized over N rays at once (arrays of shape
(N, 3)); a missed ray gets t = NaN.
"""

import math
from dataclasses import dataclass, field

import numpy as np

_EPS_T = 1e-9


def rotation_matrix(tilt_x: float, tilt_y: float) -> np.ndarray:
    """R = Ry(tilt_y) @ Rx(tilt_x); maps surface-local vectors to global."""
    cx, sx = math.cos(tilt_x), math.sin(tilt_x)
    cy, sy = math.cos(tilt_y), math.sin(tilt_y)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return ry @ rx


@dataclass
class Surface:
    """Base interface every concrete surface type implements.

    vertex_z: position of the surface vertex on the optical axis.
    semi_diameter: clear aperture radius (rays outside this miss the surface).
    decenter / tilt_x / tilt_y / aperture_aspect: see module docstring.
    """

    vertex_z: float
    semi_diameter: float
    decenter: tuple = field(default=(0.0, 0.0), kw_only=True)
    tilt_x: float = field(default=0.0, kw_only=True)
    tilt_y: float = field(default=0.0, kw_only=True)
    aperture_aspect: float = field(default=1.0, kw_only=True)
    rotation_override: object = field(default=None, kw_only=True)   # (3, 3) local->global matrix, replaces tilts

    # curvature c = 1/R and conic constant k; subclasses override.
    def _c_k(self):
        return 0.0, 0.0

    @property
    def vertex(self) -> np.ndarray:
        return np.array([self.decenter[0], self.decenter[1], self.vertex_z], dtype=float)

    @property
    def rotation(self) -> np.ndarray:
        if self.rotation_override is not None:
            return np.asarray(self.rotation_override, dtype=float)
        return rotation_matrix(self.tilt_x, self.tilt_y)

    def _local_intersect(self, lo, ld):
        """Intersection in the surface frame; conic family by default."""
        c, k = self._c_k()
        return _conic_intersect_local(lo, ld, c, k, self.semi_diameter, self.aperture_aspect)

    def intersect(self, origins, directions):
        """Vectorized ray-surface intersection in global coordinates.

        origins, directions: (N, 3) arrays (directions need not be unit
        length for the geometry, but the returned t is in their units).
        Returns (t, points, normals): t is (N,) with NaN for a miss, points
        and normals are (N, 3) (normals are unit length, arbitrary sign;
        rows for misses are NaN).
        """
        o = np.atleast_2d(np.asarray(origins, dtype=float))
        d = np.atleast_2d(np.asarray(directions, dtype=float))
        rot = self.rotation
        lo = (o - self.vertex) @ rot          # R^T applied to row vectors
        ld = d @ rot
        t, lp, ln = self._local_intersect(lo, ld)
        points = lp @ rot.T + self.vertex
        normals = ln @ rot.T
        return t, points, normals


def _in_aperture(x, y, semi_diameter, aspect):
    return (x / semi_diameter) ** 2 + (y / (semi_diameter * aspect)) ** 2 <= 1.0


def _conic_intersect_local(o, d, c, k, semi_diameter, aspect=1.0):
    """Solve the quadratic from the implicit conic equation (module
    docstring) for every ray; pick the nearest forward root that lies in the
    clear aperture. c == 0 is the plane (the quadratic degenerates)."""
    n = o.shape[0]
    t_out = np.full(n, np.nan)
    p_out = np.full((n, 3), np.nan)
    n_out = np.full((n, 3), np.nan)

    ox, oy, oz = o[:, 0], o[:, 1], o[:, 2]
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]

    if c == 0.0:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -oz / dz
        ok = (np.abs(dz) > 1e-14) & (t > _EPS_T)
        x = ox + t * dx
        y = oy + t * dy
        ok &= _in_aperture(x, y, semi_diameter, aspect)
        t_out[ok] = t[ok]
        p_out[ok] = np.stack([x[ok], y[ok], np.zeros(ok.sum())], axis=1)
        n_out[ok] = (0.0, 0.0, -1.0)
        return t_out, p_out, n_out

    A = c * (dx * dx + dy * dy + (1 + k) * dz * dz)
    B = 2 * c * (ox * dx + oy * dy + (1 + k) * oz * dz) - 2 * dz
    C = c * (ox * ox + oy * oy + (1 + k) * oz * oz) - 2 * oz

    with np.errstate(divide="ignore", invalid="ignore"):
        disc = B * B - 4 * A * C
        sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
        linear = np.abs(A) < 1e-14
        # numerically stable quadratic roots (no cancellation between B and
        # sqrt(disc), which matters for near-parabolic hits in float32):
        # q = -(B + sign(B) sqrt(disc)) / 2, roots q/A and C/q
        q = -0.5 * (B + np.copysign(sq, B))
        t1 = np.where(linear, -C / B, q / A)
        t2 = np.where(linear, np.nan, C / q)

    best = np.full(n, np.nan)
    # try the smaller root first, then the larger, mirroring the scalar
    # version this replaced (first valid root in the aperture wins). Only
    # roots on the sheet through the vertex count: the sag formula's branch
    # satisfies c z >= 0 and (1 + k) c z <= 1. Without this a ray starting
    # more than 2|R| in front of a surface concave toward it (a large clear
    # aperture, a long zoom gap) hits the far side of the sphere first.
    for t in (np.fmin(t1, t2), np.fmax(t1, t2)):
        x = ox + t * dx
        y = oy + t * dy
        z = oz + t * dz
        cz = c * z
        on_sheet = (cz >= -1e-6) & ((1 + k) * cz <= 1.0 + 1e-6)   # far sheet has c z ~ 2
        valid = np.isfinite(t) & (t > _EPS_T) & on_sheet & _in_aperture(x, y, semi_diameter, aspect)
        take = valid & np.isnan(best)
        best[take] = t[take]

    hit = np.isfinite(best)
    tb = best[hit]
    x = ox[hit] + tb * dx[hit]
    y = oy[hit] + tb * dy[hit]
    z = oz[hit] + tb * dz[hit]
    nx, ny, nz = c * x, c * y, c * (1 + k) * z - 1
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    t_out[hit] = tb
    p_out[hit] = np.stack([x, y, z], axis=1)
    n_out[hit] = np.stack([nx / norm, ny / norm, nz / norm], axis=1)
    return t_out, p_out, n_out


@dataclass
class SphericalSurface(Surface):
    """Spherical surface, radius of curvature R (signed per module docstring)."""

    radius: float

    def _c_k(self):
        return (1.0 / self.radius if self.radius != 0.0 else 0.0), 0.0


@dataclass
class ParabolicSurface(Surface):
    """Parabolic surface (conic constant k = -1), e.g. a Newtonian primary mirror.

    Sag reduces exactly to z = r^2/(2R) -- the standard telescope-mirror
    parabola formula -- independent of aperture (no small-angle approximation
    involved in this reduction, unlike the sphere-vs-parabola *difference*
    which is where the approximation error would show up)."""

    radius: float

    def _c_k(self):
        return (1.0 / self.radius if self.radius != 0.0 else 0.0), -1.0


@dataclass
class ConicSurface(Surface):
    """General conic surface (sphere/parabola/ellipse/hyperbola via conic constant k)."""

    radius: float
    conic_constant: float

    def _c_k(self):
        return (1.0 / self.radius if self.radius != 0.0 else 0.0), self.conic_constant


@dataclass
class PlaneSurface(Surface):
    """Flat surface (e.g. a Newtonian's flat secondary, or a stop/aperture plane)."""


# --- freeform (sag-defined) surfaces ---------------------------------------

@dataclass
class SagSurface(Surface):
    """Surface defined by an explicit sag z = sag(x, y) in its local frame
    (vertex at the origin, +z toward the image side). Subclasses supply
    `sag` and `sag_gradient`; the ray intersection is a vectorized Newton
    iteration on the ray parameter t for F(t) = z(t) - sag(x(t), y(t)) = 0,
    started on the vertex plane. Meant for smooth, gently sloped freeform
    surfaces (progressive lens surfaces, aspheres) where the sag is a single-
    valued function over the aperture; rays that do not converge count as
    misses.

    Normals are (sag_x, sag_y, -1) normalized -- the same orientation the
    conic surfaces return. Not available in the CUDA/C++ port (the table
    format covers conics and planes only)."""

    newton_iterations: int = field(default=30, kw_only=True)
    newton_tolerance: float = field(default=1e-11, kw_only=True)

    def sag(self, x, y):
        raise NotImplementedError

    def sag_gradient(self, x, y):
        """Returns (dsag/dx, dsag/dy)."""
        raise NotImplementedError

    def _local_intersect(self, lo, ld):
        n = lo.shape[0]
        ox, oy, oz = lo[:, 0], lo[:, 1], lo[:, 2]
        dx, dy, dz = ld[:, 0], ld[:, 1], ld[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -oz / dz
            converged = np.zeros(n, dtype=bool)
            for _ in range(self.newton_iterations):
                x, y, z = ox + t * dx, oy + t * dy, oz + t * dz
                f = z - self.sag(x, y)
                zx, zy = self.sag_gradient(x, y)
                fp = dz - zx * dx - zy * dy
                converged = np.abs(f) < self.newton_tolerance
                if converged.all():
                    break
                t = np.where(converged, t, t - f / fp)
            x, y, z = ox + t * dx, oy + t * dy, oz + t * dz
            converged = np.abs(z - self.sag(x, y)) < 10 * self.newton_tolerance
            hit = converged & np.isfinite(t) & (t > _EPS_T) & _in_aperture(x, y, self.semi_diameter,
                                                                          self.aperture_aspect)
        zx, zy = self.sag_gradient(x, y)
        inv = 1.0 / np.sqrt(zx * zx + zy * zy + 1.0)
        t_out = np.where(hit, t, np.nan)
        pts = np.where(hit[:, None], np.stack([x, y, z], axis=1), np.nan)
        nrm = np.where(hit[:, None], np.stack([zx * inv, zy * inv, -inv], axis=1), np.nan)
        return t_out, pts, nrm


@dataclass
class PolynomialSurface(SagSurface):
    """Conic base plus an XY polynomial:
    sag = c r^2 / (1 + sqrt(1 - (1 + k) c^2 r^2)) + sum a_ij x^i y^j.

    radius = 0 means a flat base; `coefficients` maps (i, j) -> a_ij (mm^(1-i-j))."""

    radius: float = 0.0
    conic_constant: float = 0.0
    coefficients: dict = field(default_factory=dict)

    def sag(self, x, y):
        c = 1.0 / self.radius if self.radius else 0.0
        r2 = x * x + y * y
        root = np.sqrt(np.maximum(1.0 - (1.0 + self.conic_constant) * c * c * r2, 0.0))
        z = c * r2 / (1.0 + root)
        for (i, j), a in self.coefficients.items():
            z = z + a * x ** i * y ** j
        return z

    def sag_gradient(self, x, y):
        c = 1.0 / self.radius if self.radius else 0.0
        r2 = x * x + y * y
        root = np.sqrt(np.maximum(1.0 - (1.0 + self.conic_constant) * c * c * r2, 1e-12))
        zx, zy = c * x / root, c * y / root
        for (i, j), a in self.coefficients.items():
            if i:
                zx = zx + a * i * x ** (i - 1) * y ** j
            if j:
                zy = zy + a * j * x ** i * y ** (j - 1)
        return zx, zy


@dataclass
class GridSurface(SagSurface):
    """Sag given on a rectangular grid (z[iy, ix] at (x[ix], y[iy])),
    interpolated with a bicubic spline -- the usual way a progressive or
    freeform lens surface is specified. The grid must cover the clear
    aperture (the spline clamps outside it)."""

    x_grid: object = None
    y_grid: object = None
    z_grid: object = None

    def __post_init__(self):
        from scipy.interpolate import RectBivariateSpline
        self._spline = RectBivariateSpline(np.asarray(self.x_grid, float), np.asarray(self.y_grid, float),
                                           np.asarray(self.z_grid, float).T, kx=3, ky=3, s=0)

    def sag(self, x, y):
        return self._spline.ev(x, y)

    def sag_gradient(self, x, y):
        return self._spline.ev(x, y, dx=1), self._spline.ev(x, y, dy=1)


@dataclass
class EvenAsphereSurface(SagSurface):
    """Rotationally symmetric even asphere -- the standard camera-lens
    asphere form (Zemax "Even Asphere", CODE V ASP):

        sag(r) = c r^2 / (1 + sqrt(1 - (1+k) c^2 r^2)) + sum_i A_{2i} r^{2i}

    `coefficients` maps the even power 2i (4, 6, ..., 20) to A_{2i}
    (mm^(1-2i)). A2 (power 2) is accepted too. Conic convention: k is the
    conic constant (sphere 0, parabola -1); patents that tabulate
    "K" = k + 1 must be converted on entry (see imaging/prescription.py).

    Intersection: the base conic is intersected exactly first (closed-form
    quadratic, with an unbounded aperture) and that t seeds the Newton
    iteration of SagSurface, which then only has to absorb the polynomial
    departure -- robust for strongly curved camera-lens surfaces where a
    vertex-plane start can jump to the wrong sheet."""

    radius: float = 0.0
    conic_constant: float = 0.0
    coefficients: dict = field(default_factory=dict)

    def _c_k(self):
        return (1.0 / self.radius if self.radius else 0.0), self.conic_constant

    def sag_r2(self, r2):
        c, k = self._c_k()
        root = np.sqrt(np.maximum(1.0 - (1.0 + k) * c * c * r2, 0.0))
        z = c * r2 / (1.0 + root)
        for p, a in self.coefficients.items():
            z = z + a * r2 ** (p / 2)
        return z

    def sag(self, x, y):
        return self.sag_r2(x * x + y * y)

    def dsag_dr2(self, r2):
        """d sag / d(r^2); the gradient is (2x, 2y) times this."""
        c, k = self._c_k()
        root = np.sqrt(np.maximum(1.0 - (1.0 + k) * c * c * r2, 1e-12))
        # d/d(r2) [c r2 / (1 + root)] = c / (2 root)  (exact identity)
        g = c / (2.0 * root)
        for p, a in self.coefficients.items():
            h = p / 2
            if h == 1:
                g = g + a
            else:
                g = g + a * h * r2 ** (h - 1)
        return g

    def sag_gradient(self, x, y):
        g = self.dsag_dr2(x * x + y * y)
        return 2.0 * x * g, 2.0 * y * g

    def _local_intersect(self, lo, ld):
        c, k = self._c_k()
        if not self.coefficients:
            return _conic_intersect_local(lo, ld, c, k, self.semi_diameter, self.aperture_aspect)
        t0, _, _ = _conic_intersect_local(lo, ld, c, k, 1e9, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_plane = -lo[:, 2] / ld[:, 2]
        t_seed = np.where(np.isfinite(t0), t0, t_plane)
        return self._newton_from(lo, ld, t_seed)

    def _newton_from(self, lo, ld, t):
        ox, oy, oz = lo[:, 0], lo[:, 1], lo[:, 2]
        dx, dy, dz = ld[:, 0], ld[:, 1], ld[:, 2]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for _ in range(self.newton_iterations):
                x, y, z = ox + t * dx, oy + t * dy, oz + t * dz
                f = z - self.sag(x, y)
                if np.all(np.abs(f[np.isfinite(f)]) < self.newton_tolerance):
                    break
                zx, zy = self.sag_gradient(x, y)
                fp = dz - zx * dx - zy * dy
                t = t - f / fp
            x, y, z = ox + t * dx, oy + t * dy, oz + t * dz
            ok = np.abs(z - self.sag(x, y)) < 10 * self.newton_tolerance
            hit = ok & np.isfinite(t) & (t > _EPS_T) & _in_aperture(x, y, self.semi_diameter,
                                                                   self.aperture_aspect)
            zx, zy = self.sag_gradient(x, y)
            inv = 1.0 / np.sqrt(zx * zx + zy * zy + 1.0)
        t_out = np.where(hit, t, np.nan)
        pts = np.where(hit[:, None], np.stack([x, y, z], axis=1), np.nan)
        nrm = np.where(hit[:, None], np.stack([zx * inv, zy * inv, -inv], axis=1), np.nan)
        return t_out, pts, nrm
