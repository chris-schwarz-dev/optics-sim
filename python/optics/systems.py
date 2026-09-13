"""Named example optical systems used for demos and validation.

Each factory function returns a sequential list of surfaces (surfaces.py)
plus the glasses (materials.py) between them, ready for raytrace.py.
"""


def plano_convex_singlet(focal_length_mm: float, glass_name: str = "N-BK7"):
    """Simple plano-convex singlet lens -- first validation target
    (DESIGN.md section 8: known spherical aberration at a given f-number)."""
    raise NotImplementedError


def achromatic_doublet(focal_length_mm: float):
    """Two-element achromat -- demonstrates chromatic aberration correction
    relative to the singlet above."""
    raise NotImplementedError


def newtonian_telescope(aperture_mm: float, focal_ratio: float,
                         secondary_obstruction_ratio: float, n_spider_vanes: int = 4):
    """Parabolic primary + flat secondary + spider vanes. Validation target:
    zero on-axis spherical aberration (the parabola's defining property),
    visible off-axis coma, and spider diffraction spikes in the PSF."""
    raise NotImplementedError
