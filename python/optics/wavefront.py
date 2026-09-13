"""Optical path difference (OPD) extraction: the bridge from ray tracing
to wave optics.

Computes on-axis OPD across the pupil, relative to a near-axis (paraxial)
reference ray, from a radial fan of traced rays -- then revolves that 1D
profile into the 2D map diffraction.pupil_function() needs. See
DESIGN.md section 2 for why this connection is the standard way to link
geometric and wave optics.

v1 scope limitation (be explicit, don't overclaim): the reference used
here is a flat plane at the paraxial focus z, perpendicular to the axis --
not a true reference sphere centered on the exit pupil, which is what a
fully rigorous OPD definition requires. For a slow, well-corrected system
the difference between a plane and the true reference sphere is itself
just a small defocus-like term, not a new aberration shape, so this is a
reasonable approximation for the validated on-axis cases here -- but it
is a deliberate simplification, not the rigorous definition, and is
noted as an open item rather than silently assumed away.

On-axis only: revolving a 1D radial profile into a 2D map is only valid
because an on-axis field point in a rotationally symmetric system has
rotationally symmetric aberrations (spherical + defocus). Off-axis
aberrations (coma, astigmatism) are NOT rotationally symmetric and would
need genuine 2D (both meridional and sagittal) ray fans -- out of scope
here, not attempted.
"""

import math

import numpy as np

from .raytrace import axis_crossing_z, point_at_z, trace_heights


def paraxial_focus_z(system, field_angle: float = 0.0, wavelength_um: float = 0.5876,
                      height: float = 1e-4) -> float:
    """Locate the paraxial (near-axis) focus via a single very-small-height ray."""
    result = trace_heights(system, field_angle, [wavelength_um], [height])[wavelength_um][0]
    if result.vignetted:
        raise ValueError("paraxial reference ray was vignetted -- check system geometry")
    return axis_crossing_z(result.path[-1], result.final_direction)


def opd_radial_profile(system, wavelength_um: float, n_samples: int = 32, focus_z: float = None):
    """On-axis OPD (in waves) as a function of pupil height, relative to
    the near-axis ray (height ~ 0, which is defined as OPD = 0 by
    convention here), for a rotationally symmetric system.

    Heights are sampled from a small nonzero value (not exactly 0, which
    is degenerate for axis_crossing_z) out to 99% of the full aperture
    (not exactly 100%, to avoid the floating-point edge-of-aperture
    vignetting artifact documented in raytrace.trace_heights' callers in
    test_raytrace.py).

    Returns (heights_mm, opd_waves) arrays.
    """
    if focus_z is None:
        focus_z = paraxial_focus_z(system, wavelength_um=wavelength_um)

    aperture = system.elements[0].surface.semi_diameter
    heights = np.linspace(1e-4, 0.99 * aperture, n_samples)
    fan = trace_heights(system, field_angle=0.0, wavelengths_um=[wavelength_um],
                         heights=list(heights))[wavelength_um]

    wavelength_mm = wavelength_um * 1e-3
    opl_values = []
    for result in fan:
        if result.vignetted:
            opl_values.append(np.nan)
            continue
        end_xy = point_at_z(result.path[-1], result.final_direction, focus_z)
        extra = math.dist(result.path[-1], (end_xy[0], end_xy[1], focus_z))
        # Final segment (last surface to reference plane) travels in the
        # medium after the last surface (final_index), not necessarily 1.0
        # in general, though every v1 system ends in air.
        opl_values.append(result.opl + result.final_index * extra)

    opl_values = np.array(opl_values)
    reference_opl = opl_values[0]  # smallest height = paraxial reference, OPD := 0
    opd_waves = (opl_values - reference_opl) / wavelength_mm
    return heights, opd_waves


def opd_map_from_radial_profile(shape, heights_mm: np.ndarray, opd_waves: np.ndarray,
                                 aperture_radius_px: float, aperture_radius_mm: float) -> np.ndarray:
    """Revolves the 1D on-axis radial OPD profile (opd_radial_profile) into
    a 2D map matching an aperture_mask of the given shape, for
    diffraction.pupil_function(). Valid only for on-axis, rotationally
    symmetric aberrations -- see module docstring.

    Pixels outside the sampled height range (i.e. outside the aperture,
    where the aperture mask is already 0) get OPD 0 rather than NaN, so a
    stray 0 * NaN can't corrupt the masked-out region of the pupil function.
    """
    ny, nx = shape
    y, x = np.indices(shape).astype(float)
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    r_px = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    r_mm = r_px / aperture_radius_px * aperture_radius_mm
    return np.interp(r_mm, heights_mm, opd_waves, left=0.0, right=0.0)
