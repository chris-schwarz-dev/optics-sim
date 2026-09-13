"""Exact sequential ray tracing through an optical system.

No paraxial approximation: rays are traced in full 3D via vector Snell's
law / the law of reflection at each surface in turn. This is what produces
spherical aberration, coma, astigmatism, field curvature, and distortion
as natural outputs (see DESIGN.md section 2) rather than requiring a
separate perturbative (Seidel) model.
"""

from dataclasses import dataclass


@dataclass
class Ray:
    """A single ray: origin point, unit direction, and wavelength (for dispersion)."""

    origin: tuple
    direction: tuple
    wavelength_um: float


def refract(incident_dir, normal, n1: float, n2: float):
    """Vector form of Snell's law. Returns the refracted direction, or None
    on total internal reflection."""
    raise NotImplementedError


def reflect(incident_dir, normal):
    """Law of reflection in vector form."""
    raise NotImplementedError


def trace_ray(ray: Ray, system) -> list:
    """Trace one ray sequentially through every surface of `system`.

    Returns the list of intersection points (the ray path) for spot-diagram
    and OPD-extraction use; raises/flags on a miss (ray falls outside a
    surface's clear aperture, or total internal reflection).
    """
    raise NotImplementedError


def trace_fan(system, field_angle: float, wavelengths_um: list, n_rays: int):
    """Trace a fan of rays from one field point, across given wavelengths.

    This is the primary entry point for both spot diagrams (geometric
    aberrations, including chromatic) and, later, OPD extraction for the
    diffraction pipeline (wavefront.py).
    """
    raise NotImplementedError
