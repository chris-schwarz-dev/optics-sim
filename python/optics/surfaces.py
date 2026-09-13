"""Optical surface geometry: definition and ray intersection.

Each surface sits on the shared optical (z) axis at a given vertex position
and defines a local sag function z(r). Ray intersection is exact (no
paraxial approximation) — solved via the surface's implicit form, not a
small-angle linearization. See DESIGN.md section 2.

Sign/units convention (to be fixed here once implementation starts):
radius of curvature sign, ray parametrization, and units (mm vs. m) all
need to be pinned down explicitly and documented, since this is where most
ray-tracer implementation bugs hide.
"""

from dataclasses import dataclass


@dataclass
class Surface:
    """Base interface every concrete surface type implements.

    vertex_z: position of the surface vertex on the optical axis.
    semi_diameter: clear aperture radius (rays outside this miss the surface).
    """

    vertex_z: float
    semi_diameter: float

    def sag(self, r: float) -> float:
        """Surface sag z(r) relative to the vertex (r = radial distance from axis)."""
        raise NotImplementedError

    def intersect(self, ray_origin, ray_direction):
        """Exact ray-surface intersection point, or None if no hit within aperture."""
        raise NotImplementedError

    def normal(self, point):
        """Unit surface normal at a point on the surface."""
        raise NotImplementedError


@dataclass
class SphericalSurface(Surface):
    """Spherical surface, radius of curvature R (signed per convention above)."""

    radius: float


@dataclass
class ParabolicSurface(Surface):
    """Parabolic surface (conic constant k = -1), e.g. a Newtonian primary mirror."""

    radius: float  # vertex radius of curvature


@dataclass
class ConicSurface(Surface):
    """General conic surface (sphere/parabola/ellipse/hyperbola via conic constant k)."""

    radius: float
    conic_constant: float


@dataclass
class PlaneSurface(Surface):
    """Flat surface (e.g. a Newtonian's flat secondary, or a stop/aperture plane)."""
