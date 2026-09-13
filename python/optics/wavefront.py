"""Optical path difference (OPD) extraction: the bridge from ray tracing
to wave optics.

Computes OPD across the exit pupil, relative to a reference sphere
centered on the paraxial image point, from a fan of traced rays. This OPD
map feeds diffraction.py to build the complex pupil function. See
DESIGN.md section 2 for why this is the standard way to connect geometric
and wave optics (rather than two disconnected models).
"""


def reference_sphere_center(system, field_angle: float):
    """Paraxial image point for the given field angle (defines the
    reference sphere the OPD is measured against)."""
    raise NotImplementedError


def compute_opd(traced_rays, reference_center) -> "numpy.ndarray":
    """Optical path difference at each pupil sample point, relative to the
    reference sphere. Units: waves or length, to be fixed at
    implementation time and documented here."""
    raise NotImplementedError
