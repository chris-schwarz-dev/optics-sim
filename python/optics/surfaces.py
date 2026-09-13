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
"""

import math
from dataclasses import dataclass


@dataclass
class Surface:
    """Base interface every concrete surface type implements.

    vertex_z: position of the surface vertex on the optical axis.
    semi_diameter: clear aperture radius (rays outside this miss the surface).
    """

    vertex_z: float
    semi_diameter: float

    def local_intersect(self, origin, direction):
        """Ray-surface intersection in the surface's local frame (vertex at
        origin). Returns (t, point, normal) for the closest valid forward
        hit within the clear aperture, or None on a miss."""
        raise NotImplementedError

    def intersect(self, origin, direction):
        """Ray-surface intersection in global coordinates (ray origin/dir
        already in the system's global frame; only a z-translation to the
        vertex is applied, since v1 systems are coaxial -- no tilt/decenter)."""
        local_origin = (origin[0], origin[1], origin[2] - self.vertex_z)
        hit = self.local_intersect(local_origin, direction)
        if hit is None:
            return None
        t, point, normal = hit
        global_point = (point[0], point[1], point[2] + self.vertex_z)
        return t, global_point, normal


def _normalize(v):
    n = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    return (v[0] / n, v[1] / n, v[2] / n)


def _conic_intersect(origin, direction, c: float, k: float, semi_diameter: float):
    """Shared implementation for sphere/parabola/general conic: solves the
    quadratic from the implicit conic equation above. c=0 is handled as a
    plane (degenerate conic, avoids division by zero in the quadratic
    formula's A coefficient)."""
    ox, oy, oz = origin
    dx, dy, dz = direction

    if c == 0.0:
        return _plane_intersect(origin, direction, semi_diameter)

    A = c * (dx * dx + dy * dy + (1 + k) * dz * dz)
    B = 2 * c * (ox * dx + oy * dy + (1 + k) * oz * dz) - 2 * dz
    C = c * (ox * ox + oy * oy + (1 + k) * oz * oz) - 2 * oz

    if abs(A) < 1e-14:
        # Degenerates to linear (e.g. direction has dz=0 and k=-1 term
        # vanishes for a parabola hit parallel to its own axis tangent).
        if abs(B) < 1e-14:
            return None
        t_candidates = [-C / B]
    else:
        disc = B * B - 4 * A * C
        if disc < 0:
            return None
        sqrt_disc = math.sqrt(disc)
        t_candidates = [(-B - sqrt_disc) / (2 * A), (-B + sqrt_disc) / (2 * A)]

    best = None
    for t in sorted(t for t in t_candidates if t > 1e-9):
        x = ox + t * dx
        y = oy + t * dy
        z = oz + t * dz
        if x * x + y * y <= semi_diameter * semi_diameter:
            best = t
            break
    if best is None:
        return None

    x = ox + best * dx
    y = oy + best * dy
    z = oz + best * dz
    point = (x, y, z)

    # Normal = gradient of F(x,y,z) = c*(x^2+y^2+(1+k)z^2) - 2z, i.e.
    # (2cx, 2cy, 2c(1+k)z - 2), normalized. Oriented later by the caller
    # (raytrace.py) to point back against the incident ray, per the
    # vector Snell's law convention used there.
    nx = c * x
    ny = c * y
    nz = c * (1 + k) * z - 1
    normal = _normalize((nx, ny, nz))

    return best, point, normal


def _plane_intersect(origin, direction, semi_diameter: float):
    ox, oy, oz = origin
    dx, dy, dz = direction
    if abs(dz) < 1e-14:
        return None
    t = -oz / dz
    if t <= 1e-9:
        return None
    x = ox + t * dx
    y = oy + t * dy
    if x * x + y * y > semi_diameter * semi_diameter:
        return None
    return t, (x, y, 0.0), (0.0, 0.0, -1.0)


@dataclass
class SphericalSurface(Surface):
    """Spherical surface, radius of curvature R (signed per module docstring)."""

    radius: float

    def local_intersect(self, origin, direction):
        c = 1.0 / self.radius if self.radius != 0.0 else 0.0
        return _conic_intersect(origin, direction, c, 0.0, self.semi_diameter)


@dataclass
class ParabolicSurface(Surface):
    """Parabolic surface (conic constant k = -1), e.g. a Newtonian primary mirror.

    Sag reduces exactly to z = r^2/(2R) -- the standard telescope-mirror
    parabola formula -- independent of aperture (no small-angle approximation
    involved in this reduction, unlike the sphere-vs-parabola *difference*
    which is where the approximation error would show up)."""

    radius: float

    def local_intersect(self, origin, direction):
        c = 1.0 / self.radius if self.radius != 0.0 else 0.0
        return _conic_intersect(origin, direction, c, -1.0, self.semi_diameter)


@dataclass
class ConicSurface(Surface):
    """General conic surface (sphere/parabola/ellipse/hyperbola via conic constant k)."""

    radius: float
    conic_constant: float

    def local_intersect(self, origin, direction):
        c = 1.0 / self.radius if self.radius != 0.0 else 0.0
        return _conic_intersect(origin, direction, c, self.conic_constant, self.semi_diameter)


@dataclass
class PlaneSurface(Surface):
    """Flat surface (e.g. a Newtonian's flat secondary, or a stop/aperture plane)."""

    def local_intersect(self, origin, direction):
        return _plane_intersect(origin, direction, self.semi_diameter)
