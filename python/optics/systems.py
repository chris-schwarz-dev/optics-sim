"""Named example optical systems used for demos and validation.

Each factory function returns an OpticalSystem (raytrace.py) ready to
trace, plus (for the telescope) some bookkeeping needed by the diffraction
stage later.
"""

from dataclasses import dataclass

from .materials import FRAUNHOFER_D_UM, load_glass_catalog
from .raytrace import OpticalSystem, SurfaceElement
from .surfaces import ParabolicSurface, PlaneSurface, SphericalSurface


def plano_convex_singlet(focal_length_mm: float, glass_name: str = "N-BK7",
                          aperture_diameter_mm: float = None,
                          center_thickness_mm: float = None,
                          catalog: dict = None) -> OpticalSystem:
    """Plano-convex singlet: curved surface first, flat surface second.

    First-surface radius is sized from the thin-lens lensmaker equation
    (1/f = (n-1)/R for a plano-convex lens, R2 -> infinity) at the
    Fraunhofer d-line (587.6nm) -- a starting-point sizing only. The exact
    ray tracer, not this formula, is what determines the lens's *real*
    focal length and aberrations for a lens of finite thickness.

    aperture_diameter_mm defaults to focal_length_mm/5 (an f/5 lens --
    fast enough to show clearly measurable spherical aberration for
    validation, not a tuned "good design" choice).

    center_thickness_mm defaults to a simple geometric heuristic
    (15% of aperture diameter, floor 2mm) -- not a validated engineering
    value, just enough finite thickness for the ray tracer to have two
    distinct surfaces to work with. Thickness has only a second-order
    effect on the on-axis validation targets used here (DESIGN.md section 8).
    """
    if catalog is None:
        catalog = load_glass_catalog()
    glass = catalog[glass_name]
    n_d = glass.index_at(FRAUNHOFER_D_UM)

    if aperture_diameter_mm is None:
        aperture_diameter_mm = focal_length_mm / 5.0
    semi_diameter = aperture_diameter_mm / 2.0

    if center_thickness_mm is None:
        center_thickness_mm = max(0.15 * aperture_diameter_mm, 2.0)

    r1 = (n_d - 1.0) * focal_length_mm

    surf1 = SphericalSurface(vertex_z=0.0, semi_diameter=semi_diameter, radius=r1)
    surf2 = PlaneSurface(vertex_z=center_thickness_mm, semi_diameter=semi_diameter)

    return OpticalSystem(
        elements=[
            SurfaceElement(surface=surf1, reflective=False, material_after=glass),
            SurfaceElement(surface=surf2, reflective=False, material_after=1.0),
        ],
        initial_medium=1.0,
    )


def achromatic_doublet(focal_length_mm: float):
    """Two-element achromat. Not yet implemented: needs a second
    (flint-type) glass in the catalog with its own verified Sellmeier
    coefficients (see data/glass_catalog/README.md) plus the standard
    thin-lens achromat design equations -- deferred until the singlet
    validation (this file's primary target for now) is confirmed working."""
    raise NotImplementedError("deferred -- see docstring")


@dataclass
class NewtonianTelescope:
    """Bundles the ray-traceable primary mirror with the obstruction/spider
    parameters needed later by the diffraction pipeline (diffraction.py),
    which applies them directly to the pupil mask rather than through this
    ray-traced system -- see newtonian_telescope()'s docstring for why."""

    system: OpticalSystem
    aperture_mm: float
    focal_length_mm: float
    secondary_obstruction_ratio: float
    n_spider_vanes: int


def newtonian_telescope(aperture_mm: float, focal_ratio: float,
                         secondary_obstruction_ratio: float = 0.2,
                         n_spider_vanes: int = 4) -> NewtonianTelescope:
    """Parabolic primary mirror only.

    Scope limitation (discovered during implementation, not part of the
    original plan): a real Newtonian's secondary is tilted ~45 degrees to
    fold the beam out the side of the tube, but surfaces.py's ray tracer
    only supports coaxial surfaces (translation along z, no tilt/decenter)
    for v1. Adding tilt support is deferred rather than silently faked.

    This does not block either Newtonian validation target in DESIGN.md
    section 8, because both are properties that don't depend on the fold
    geometry: on/off-axis aberration behavior is a property of the
    parabolic primary alone (what this function returns, ray-traceable),
    and the obstruction+spider diffraction pattern is a property of the
    pupil geometry, applied directly as a mask in diffraction.py
    (circular_aperture_mask/spider_vane_mask) rather than by ray-tracing
    an actual secondary. secondary_obstruction_ratio and n_spider_vanes
    are carried on the returned object purely so a caller building that
    mask has them at hand; the ray-traced `system` does not use them.

    Vertex radius of curvature |R| = 2*focal_length for a parabolic mirror
    (standard telescope-mirror relation, from the paraboloid's reflective
    focus property). Sign: negative, under this module's radius
    convention (surfaces.py: positive R bulges convex toward -z, i.e.
    toward the incoming ray -- correct for a lens's first surface, but
    the opposite of what a *mirror* facing the incoming beam needs, which
    must be concave toward -z to focus it. This was caught by the exact
    ray tracer during implementation (rays converged behind the mirror,
    on its far/convex side) rather than assumed correct up front.
    """
    focal_length_mm = aperture_mm * focal_ratio
    primary_radius = -2.0 * focal_length_mm
    primary = ParabolicSurface(vertex_z=0.0, semi_diameter=aperture_mm / 2.0, radius=primary_radius)

    system = OpticalSystem(
        elements=[SurfaceElement(surface=primary, reflective=True)],
        initial_medium=1.0,
    )
    return NewtonianTelescope(
        system=system,
        aperture_mm=aperture_mm,
        focal_length_mm=focal_length_mm,
        secondary_obstruction_ratio=secondary_obstruction_ratio,
        n_spider_vanes=n_spider_vanes,
    )
