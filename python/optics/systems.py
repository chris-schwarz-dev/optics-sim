"""Named example optical systems used for demos and validation.

Each factory function returns an OpticalSystem (raytrace.py) ready to
trace, plus (for the telescope) some bookkeeping needed by the diffraction
stage later.
"""

from dataclasses import dataclass

import math

from .materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM, load_glass_catalog
from .raytrace import OpticalSystem, SurfaceElement, effective_focal_length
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


def achromatic_doublet(focal_length_mm: float, crown: str = "N-BK7", flint: str = "N-F2",
                       aperture_diameter_mm: float = None, crown_thickness_mm: float = None,
                       flint_thickness_mm: float = None, catalog: dict = None) -> OpticalSystem:
    """Cemented achromatic doublet: a biconvex crown element cemented to a
    plano-concave flint (flat back), first surface facing the beam.

    Design from thin-lens achromat theory: with Abbe numbers
    V = (n_d - 1) / (n_F - n_C), the element powers that cancel first-order
    longitudinal chromatic aberration are

        phi_crown = phi * V1 / (V1 - V2),   phi_flint = -phi * V2 / (V1 - V2)

    (phi = 1/f). The flint's back surface is flat, which fixes the shared
    cemented radius R2 = (n2 - 1) / phi_flint and then the crown's front
    radius from phi_crown = (n1 - 1) (1/R1 - 1/R2). Because the real lenses
    are thick, all radii are then scaled (a few fixed-point iterations on the
    *traced* effective focal length) so `focal_length_mm` is the true EFL.

    Defaults: f/10, crown thickness 0.06 * D (min 2 mm), flint 0.04 * D
    (min 1.5 mm) -- plausible catalog-like values, not a tuned design.
    Spherical aberration is not minimized (the free "bending" is fixed by the
    flat back); the design target here is achromatism, verified by tracing in
    tests/test_doublet.py. Catalog glass pairs with enough V-number
    difference (e.g. N-BK7 + N-F2 or N-SF5) work.
    """
    if catalog is None:
        catalog = load_glass_catalog()
    g1, g2 = catalog[crown], catalog[flint]

    def abbe_and_nd(g):
        nd = g.index_at(FRAUNHOFER_D_UM)
        return nd, (nd - 1.0) / (g.index_at(FRAUNHOFER_F_UM) - g.index_at(FRAUNHOFER_C_UM))

    n1, v1 = abbe_and_nd(g1)
    n2, v2 = abbe_and_nd(g2)
    if v1 <= v2:
        raise ValueError("crown must have a larger Abbe number than the flint")

    if aperture_diameter_mm is None:
        aperture_diameter_mm = focal_length_mm / 10.0
    semi = aperture_diameter_mm / 2.0
    t1 = crown_thickness_mm if crown_thickness_mm is not None else max(0.06 * aperture_diameter_mm, 2.0)
    t2 = flint_thickness_mm if flint_thickness_mm is not None else max(0.04 * aperture_diameter_mm, 1.5)

    def build(f_design):
        phi = 1.0 / f_design
        phi1 = phi * v1 / (v1 - v2)
        phi2 = -phi * v2 / (v1 - v2)
        r2 = float((n2 - 1.0) / phi2)
        r1 = float(1.0 / (phi1 / (n1 - 1.0) + 1.0 / r2))
        return OpticalSystem(
            elements=[
                SurfaceElement(SphericalSurface(vertex_z=0.0, semi_diameter=semi, radius=r1), False, g1),
                SurfaceElement(SphericalSurface(vertex_z=t1, semi_diameter=semi, radius=r2), False, g2),
                SurfaceElement(PlaneSurface(vertex_z=t1 + t2, semi_diameter=semi), False, 1.0),
            ],
            initial_medium=1.0,
        )

    f_design = focal_length_mm
    system = build(f_design)
    for _ in range(6):
        f_real = effective_focal_length(system, FRAUNHOFER_D_UM)
        if abs(f_real - focal_length_mm) < 1e-6 * focal_length_mm:
            break
        f_design *= focal_length_mm / f_real
        system = build(f_design)
    return system


@dataclass
class NewtonianTelescope:
    """A Newtonian reflector in two ray-traceable forms plus the
    obstruction parameters for the diffraction stage.

    system:         the parabolic primary alone (the "unfolded" telescope; the
                    flat fold changes no path lengths, so aberrations are
                    identical -- verified in tests/test_newtonian_fold.py).
    folded_system:  primary + 45-degree flat secondary on the optical axis,
                    folding the beam sideways (+x) to the focus.
    focus_point:    where the on-axis beam focuses in the folded system.
    secondary_obstruction_ratio / n_spider_vanes: used to build the
    secondary-shadow and spider masks in diffraction.psf_from_wavefront
    (obstructions are masks on the exit pupil, not traced).
    """

    system: OpticalSystem
    aperture_mm: float
    focal_length_mm: float
    secondary_obstruction_ratio: float
    n_spider_vanes: int
    folded_system: OpticalSystem = None
    focus_point: tuple = None
    secondary_projected_radius_mm: float = None


def newtonian_telescope(aperture_mm: float, focal_ratio: float,
                         secondary_obstruction_ratio: float = 0.2,
                         n_spider_vanes: int = 4) -> NewtonianTelescope:
    """Parabolic Newtonian reflector.

    Primary: paraboloid, vertex radius |R| = 2f (the paraboloid's focus is
    at f = R/2), at z = 0, concave toward the incoming beam (-z side). Under
    this package's sign convention (surfaces.py: positive R = center of
    curvature on +z) a mirror facing the beam therefore has R = -2f. The exact
    ray tracer caught the opposite (lens-like) sign during early development:
    rays converged behind the mirror.

    Secondary (folded_system): a flat on the axis at z = -f + h, tilted
    45 degrees about y (surfaces.Surface.tilt_y), reflecting the beam to +x
    so the focus sits at (h, 0, -f + h). The secondary is elliptical so its
    projection onto the beam is a circle of radius
    r_sec = secondary_obstruction_ratio * aperture/2 (the shadow it casts on the
    primary). h is chosen so the converging cone at the secondary (radius
    a*h/f) fills ~87% of that, leaving margin for off-axis field:

        h = f * secondary_obstruction_ratio / 1.15
    """
    focal_length_mm = aperture_mm * focal_ratio
    a = aperture_mm / 2.0
    primary = ParabolicSurface(vertex_z=0.0, semi_diameter=a, radius=-2.0 * focal_length_mm)
    primary_element = SurfaceElement(surface=primary, reflective=True)

    h = focal_length_mm * secondary_obstruction_ratio / 1.15
    r_sec = secondary_obstruction_ratio * a
    secondary = PlaneSurface(vertex_z=-focal_length_mm + h,
                             semi_diameter=r_sec * math.sqrt(2.0), aperture_aspect=1.0 / math.sqrt(2.0),
                             tilt_y=math.pi / 4.0)

    return NewtonianTelescope(
        system=OpticalSystem(elements=[primary_element], initial_medium=1.0),
        aperture_mm=aperture_mm,
        focal_length_mm=focal_length_mm,
        secondary_obstruction_ratio=secondary_obstruction_ratio,
        n_spider_vanes=n_spider_vanes,
        folded_system=OpticalSystem(
            elements=[primary_element, SurfaceElement(surface=secondary, reflective=True)],
            initial_medium=1.0),
        focus_point=(h, 0.0, -focal_length_mm + h),
        secondary_projected_radius_mm=r_sec,
    )
