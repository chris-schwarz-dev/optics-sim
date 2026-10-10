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

The core (`trace_bundle`) is vectorized over N rays at once; `trace_ray`
and `trace_heights` are thin per-ray conveniences on top of it. Surfaces may
be tilted/decentered (surfaces.py), so the trace is fully 3D: it does not
assume the beam stays in the y-z plane.
"""

import math
from dataclasses import dataclass, field

import numpy as np


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def refract(incident_dir, normal, n1: float, n2: float):
    """Vector form of Snell's law, accepting a single (3,) vector or (N, 3)
    arrays. The normal may have either sign (it is oriented against the
    incident ray here). Returns refracted unit directions, NaN rows where
    total internal reflection occurs (for a single vector: None on TIR).
    n1 may be an (N,) array of per-ray indices."""
    single = np.ndim(incident_dir) == 1
    d = _unit(np.atleast_2d(incident_dir))
    n = _unit(np.atleast_2d(normal))
    dn = np.sum(d * n, axis=1, keepdims=True)
    n = np.where(dn > 0, -n, n)
    mu = np.reshape(np.asarray(n1, dtype=float) / n2, (-1, 1))
    cos_i = -np.sum(d * n, axis=1, keepdims=True)
    sin2_t = mu * mu * (1 - cos_i * cos_i)
    tir = sin2_t > 1.0
    cos_t = np.sqrt(np.where(tir, 0.0, 1.0 - sin2_t))
    out = mu * d + (mu * cos_i - cos_t) * n
    out = np.where(tir, np.nan, out)
    if single:
        return None if tir[0, 0] else tuple(out[0])
    return out


def reflect(incident_dir, normal):
    """Law of reflection in vector form (invariant to normal orientation);
    single (3,) vector or (N, 3) arrays."""
    single = np.ndim(incident_dir) == 1
    d = _unit(np.atleast_2d(incident_dir))
    n = _unit(np.atleast_2d(normal))
    out = d - 2 * np.sum(d * n, axis=1, keepdims=True) * n
    return tuple(out[0]) if single else out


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
    passthrough=True: the ray is only tested against the surface's clear
    aperture and otherwise continues unchanged -- used for aperture stops.
    """

    surface: object
    reflective: bool = False
    material_after: object = 1.0
    passthrough: bool = False


@dataclass
class OpticalSystem:
    """A sequential list of surfaces, entrance to exit, plus the medium
    (usually air, index 1.0) the system is immersed in before the first
    surface.

    stop_index: index in `elements` of the aperture stop (a passthrough
    element, or any surface whose clear aperture is the stop); None means the
    first surface's aperture is the entrance pupil (the original convention).
    """

    elements: list = field(default_factory=list)
    initial_medium: object = 1.0
    stop_index: int = None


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


@dataclass
class BundleResult:
    """Vectorized trace of N rays. `points[i]` is the (N, 3) array of hit
    points on element i-1 (points[0] = the starting origins); rows after a
    ray is lost are NaN. final_point / final_dir / final_index / opl are the
    state when the ray left the system (or where it was lost)."""

    points: np.ndarray          # (n_elements + 1, N, 3)
    final_point: np.ndarray     # (N, 3) last hit point
    final_dir: np.ndarray       # (N, 3) unit direction after the last interaction
    final_index: np.ndarray     # (N,) medium index after the last interaction
    opl: np.ndarray             # (N,) optical path length origin -> final_point
    valid: np.ndarray           # (N,) bool: made it through every element
    lost_at: np.ndarray         # (N,) int: element index where lost, -1 if valid
    tir: np.ndarray             # (N,) bool: lost to total internal reflection


def trace_bundle(origins, directions, wavelength_um: float, system: OpticalSystem) -> BundleResult:
    """Trace N rays sequentially through `system`, in full 3D, accumulating
    optical path length (needed by wavefront.py's OPD extraction)."""
    pos = np.array(np.atleast_2d(origins), dtype=float)
    dirs = _unit(np.atleast_2d(directions))
    n_rays = pos.shape[0]
    idx = np.full(n_rays, _index_of(system.initial_medium, wavelength_um))
    opl = np.zeros(n_rays)
    alive = np.ones(n_rays, dtype=bool)
    lost_at = np.full(n_rays, -1, dtype=int)
    tir = np.zeros(n_rays, dtype=bool)
    points = np.full((len(system.elements) + 1, n_rays, 3), np.nan)
    points[0] = pos
    dummy_normal = np.array([0.0, 0.0, 1.0])

    for i, elem in enumerate(system.elements):
        t, hit, normal = elem.surface.intersect(pos, dirs)
        missed = alive & ~np.isfinite(t)
        lost_at[missed] = i
        alive &= ~missed
        if not alive.any():
            break

        opl = opl + np.where(alive, idx * np.where(alive, t, 0.0), 0.0)
        pos = np.where(alive[:, None], hit, pos)
        points[i + 1] = np.where(alive[:, None], hit, np.nan)
        normal = np.where(alive[:, None], normal, dummy_normal)

        if elem.passthrough:
            new_dirs = dirs
            new_idx = idx
        elif elem.reflective:
            new_dirs = reflect(dirs, normal)
            new_idx = idx
        else:
            n2 = _index_of(elem.material_after, wavelength_um)
            new_dirs = refract(dirs, normal, idx, n2)
            lost = alive & ~np.isfinite(new_dirs[:, 0])
            lost_at[lost] = i
            tir |= lost
            alive &= ~lost
            new_idx = np.where(alive, n2, idx)
        dirs = np.where(alive[:, None], new_dirs, dirs)
        idx = new_idx

    return BundleResult(points=points, final_point=pos, final_dir=dirs, final_index=idx,
                        opl=opl, valid=alive, lost_at=lost_at, tir=tir)


def trace_ray(ray: Ray, system: OpticalSystem) -> TraceResult:
    """Single-ray convenience wrapper around trace_bundle."""
    res = trace_bundle([ray.origin], [ray.direction], ray.wavelength_um, system)
    path = [tuple(res.points[0, 0])]
    for i in range(1, res.points.shape[0]):
        p = res.points[i, 0]
        if np.isfinite(p).all():
            path.append(tuple(p))
    return TraceResult(path=path, vignetted=not bool(res.valid[0]), tir=bool(res.tir[0]),
                       final_direction=tuple(res.final_dir[0]),
                       final_index=float(res.final_index[0]), opl=float(res.opl[0]))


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


def field_direction(field_angle_y: float, field_angle_x: float = 0.0):
    """Unit propagation direction of a collimated beam from an off-axis
    object at infinity. field_angle_y tilts the beam in the y-z plane (as
    the original single-angle API did); field_angle_x in the x-z plane."""
    d = np.array([math.tan(field_angle_x), math.tan(field_angle_y), 1.0])
    return d / np.linalg.norm(d)


def collimated_origins(system: OpticalSystem, xs, ys, direction):
    """Start points for collimated rays that pass through (x, y) in the
    first surface's vertex plane (z = vertex_z): back-projected along
    `direction` by a distance of ~10 aperture radii. Exact trigonometry, not
    a small-angle approximation."""
    first = system.elements[0].surface
    back = 10.0 * max(first.semi_diameter, 1.0)
    pts = np.stack([np.asarray(xs, float), np.asarray(ys, float),
                    np.full(np.shape(xs), first.vertex_z)], axis=-1)
    return pts - back * np.asarray(direction) / direction[2]


def trace_heights(system: OpticalSystem, field_angle: float, wavelengths_um: list, heights: list):
    """Trace one collimated (object-at-infinity) ray per given height, at
    the first surface's clear-aperture plane, per wavelength. Lower-level
    building block behind trace_fan -- use this directly when specific
    ray heights matter (a single near-axis ray for a paraxial reference,
    or heights deliberately inset from the aperture edge to avoid
    floating-point boundary effects under a field-angle transverse shift).

    Each ray's starting point is back-projected along `direction` so it
    passes through (x=0, y=height) exactly at the first surface's vertex
    plane (collimated_origins). Ray heights are therefore defined at the
    first surface's plane (the entrance pupil convention wavefront.py also
    uses).

    Returns {wavelength_um: [TraceResult, ...]}, one per height, in the
    given height order.
    """
    direction = field_direction(field_angle)
    heights = np.asarray(heights, dtype=float)
    origins = collimated_origins(system, np.zeros_like(heights), heights, direction)
    results = {}
    for wl in wavelengths_um:
        results[wl] = [trace_ray(Ray(origin=tuple(o), direction=tuple(direction), wavelength_um=wl), system)
                       for o in origins]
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


def effective_focal_length(system: OpticalSystem, wavelength_um: float = 0.5876, height: float = 1e-3) -> float:
    """Effective focal length from a single near-axis collimated ray:
    EFL = h / tan(exit angle to the axis). Near-axis (not paraxial-
    linearized): the ray is traced exactly, and `height` is small enough that
    aberration contributes ~height^2 relative error. Rotationally symmetric
    systems; for a mirror this returns the positive focal length."""
    direction = field_direction(0.0)
    origins = collimated_origins(system, [0.0], [height], direction)
    res = trace_bundle(origins, [direction], wavelength_um, system)
    if not res.valid[0]:
        raise ValueError("near-axis ray was vignetted")
    d = res.final_dir[0]
    return abs(height * d[2] / d[1])
