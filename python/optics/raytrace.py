"""Exact sequential ray tracing through an optical system.

No paraxial approximation: rays are traced in full 3D via the vector form
of Snell's law / the law of reflection at each surface in turn. This is
what produces spherical aberration, coma, astigmatism, field curvature,
and chromatic aberration as natural outputs (see DESIGN.md section 2)
rather than requiring a separate perturbative (Seidel) model.

Vector Snell's law (surface normal n oriented to oppose the incident
direction d, i.e. n.d < 0; mu = n1/n2):

    cos_i   = -dot(d, n)
    sin2_t  = mu^2 * (1 - cos_i^2)
    [total internal reflection if sin2_t > 1]
    cos_t   = sqrt(1 - sin2_t)
    d_refr  = mu*d + (mu*cos_i - cos_t)*n

Sanity-checked at normal incidence (d = -n, cos_i = 1): sin2_t = 0,
cos_t = 1, d_refr = mu*d + (mu-1)*n = mu*(-n) + (mu-1)*n = -n = d --
undeviated, as required for normal incidence at any index ratio.

Reflection (orientation-invariant, standard mirror formula):

    d_refl = d - 2*dot(d, n)*n
"""

import math
from dataclasses import dataclass, field


def _normalize(v):
    n = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    return (v[0] / n, v[1] / n, v[2] / n)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _orient_against(direction, normal):
    """Flip normal if needed so it points against the incident direction
    (dot(direction, normal) < 0) -- the convention refract()/reflect() assume."""
    if _dot(direction, normal) > 0:
        return (-normal[0], -normal[1], -normal[2])
    return normal


def refract(incident_dir, normal, n1: float, n2: float):
    """Vector form of Snell's law. Returns the refracted direction (unit
    vector), or None on total internal reflection."""
    d = _normalize(incident_dir)
    n = _orient_against(d, _normalize(normal))
    mu = n1 / n2
    cos_i = -_dot(d, n)
    sin2_t = mu * mu * (1 - cos_i * cos_i)
    if sin2_t > 1.0:
        return None
    cos_t = math.sqrt(1.0 - sin2_t)
    return (
        mu * d[0] + (mu * cos_i - cos_t) * n[0],
        mu * d[1] + (mu * cos_i - cos_t) * n[1],
        mu * d[2] + (mu * cos_i - cos_t) * n[2],
    )


def reflect(incident_dir, normal):
    """Law of reflection in vector form (invariant to normal orientation)."""
    d = _normalize(incident_dir)
    n = _normalize(normal)
    dn = _dot(d, n)
    return (d[0] - 2 * dn * n[0], d[1] - 2 * dn * n[1], d[2] - 2 * dn * n[2])


def _index_of(material, wavelength_um: float) -> float:
    """material is either a constant float index (e.g. 1.0 for air) or an
    object with an index_at(wavelength_um) method (materials.SellmeierGlass)."""
    if isinstance(material, (int, float)):
        return float(material)
    return material.index_at(wavelength_um)


@dataclass
class SurfaceElement:
    """One surface in a sequential system, plus what happens to the ray there.

    reflective=True: law of reflection (mirror); material_after is ignored.
    reflective=False: refraction into material_after (a constant index or
    a materials.SellmeierGlass).
    """

    surface: object
    reflective: bool = False
    material_after: object = 1.0


@dataclass
class OpticalSystem:
    """A sequential list of surfaces, entrance to exit, plus the medium
    (usually air, index 1.0) the system is immersed in before the first
    surface."""

    elements: list = field(default_factory=list)
    initial_medium: object = 1.0


@dataclass
class Ray:
    """A single ray: origin point, unit direction, and wavelength (for dispersion)."""

    origin: tuple
    direction: tuple
    wavelength_um: float


@dataclass
class TraceResult:
    path: list          # list of (x,y,z) points, including the starting origin
    vignetted: bool      # True if the ray missed a surface's clear aperture
    tir: bool = False    # True if it was lost to total internal reflection
    final_direction: tuple = None
    final_index: float = 1.0   # refractive index of the medium after the last surface
    opl: float = 0.0            # optical path length (sum of n*distance per segment) up to the last surface hit


def trace_ray(ray: Ray, system: OpticalSystem) -> TraceResult:
    """Trace one ray sequentially through every surface of `system`,
    accumulating optical path length (OPL) as it goes -- the natural place
    to get it exactly, needed by wavefront.py's OPD extraction."""
    current_point = ray.origin
    current_dir = _normalize(ray.direction)
    current_index = _index_of(system.initial_medium, ray.wavelength_um)
    path = [current_point]
    opl = 0.0

    for elem in system.elements:
        hit = elem.surface.intersect(current_point, current_dir)
        if hit is None:
            return TraceResult(path=path, vignetted=True, final_direction=current_dir,
                                final_index=current_index, opl=opl)
        _, point, normal = hit
        opl += current_index * math.dist(current_point, point)
        path.append(point)

        if elem.reflective:
            new_dir = reflect(current_dir, normal)
            new_index = current_index
        else:
            n2 = _index_of(elem.material_after, ray.wavelength_um)
            new_dir = refract(current_dir, normal, current_index, n2)
            if new_dir is None:
                return TraceResult(path=path, vignetted=True, tir=True, final_direction=current_dir,
                                    final_index=current_index, opl=opl)
            new_index = n2

        current_point, current_dir, current_index = point, new_dir, new_index

    return TraceResult(path=path, vignetted=False, final_direction=current_dir,
                        final_index=current_index, opl=opl)


def axis_crossing_z(point, direction):
    """z where the ray (point, direction) crosses the optical axis (y=0),
    assuming it stays in the meridional (y-z) plane (x=0 throughout, true
    for every ray this module constructs). Used to find where a traced
    ray actually converges, with no small-angle assumption."""
    if abs(direction[1]) < 1e-14:
        return None  # ray runs parallel to the axis, never crosses
    t = -point[1] / direction[1]
    return point[2] + t * direction[2]


def point_at_z(point, direction, target_z):
    """(x, y) of the ray (point, direction) at the given z, extrapolating
    along its current direction (exact, no approximation)."""
    if abs(direction[2]) < 1e-14:
        return None
    t = (target_z - point[2]) / direction[2]
    return (point[0] + t * direction[0], point[1] + t * direction[1])


def trace_heights(system: OpticalSystem, field_angle: float, wavelengths_um: list, heights: list):
    """Trace one collimated (object-at-infinity) ray per given height, at
    the first surface's clear-aperture plane, per wavelength. Lower-level
    building block behind trace_fan -- use this directly when specific
    ray heights matter (a single near-axis ray for a paraxial reference,
    or heights deliberately inset from the aperture edge to avoid
    floating-point boundary effects under a field-angle transverse shift).

    Each ray's starting point is back-projected along `direction` so it
    passes through (x=0, y=height) exactly at the first surface's vertex
    plane -- exact trigonometry, not a small-angle approximation:
    origin_y = height - dz*tan(field_angle), where dz is the z-distance
    from the ray's start plane to the vertex plane.

    Simplification (v1): ray heights are defined at the first surface's
    plane rather than via a proper entrance-pupil calculation, so
    off-axis field points are only approximately centered on the true
    entrance pupil. Exact for the on-axis case (field_angle=0) used by
    the primary validation targets.

    Returns {wavelength_um: [TraceResult, ...]}, one per height, in the
    given height order.
    """
    first_surface = system.elements[0].surface
    vertex_z = first_surface.vertex_z
    aperture = first_surface.semi_diameter
    start_z = vertex_z - 10.0 * max(aperture, 1.0)
    dz = vertex_z - start_z
    direction = _normalize((0.0, math.sin(field_angle), math.cos(field_angle)))

    results = {}
    for wl in wavelengths_um:
        traced = []
        for h in heights:
            origin_y = h - dz * math.tan(field_angle)
            origin = (0.0, origin_y, start_z)
            traced.append(trace_ray(Ray(origin=origin, direction=direction, wavelength_um=wl), system))
        results[wl] = traced
    return results


def trace_fan(system: OpticalSystem, field_angle: float, wavelengths_um: list, n_rays: int):
    """Trace a fan of n_rays evenly spaced from -aperture to +aperture
    (full clear aperture of the first surface) -- see trace_heights for
    the underlying mechanics and its documented simplifications."""
    aperture = system.elements[0].surface.semi_diameter
    if n_rays == 1:
        heights = [0.0]
    else:
        heights = [-aperture + 2 * aperture * i / (n_rays - 1) for i in range(n_rays)]
    return trace_heights(system, field_angle, wavelengths_um, heights)
