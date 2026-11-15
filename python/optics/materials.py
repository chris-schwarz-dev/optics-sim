"""Glass dispersion models: refractive index as a function of wavelength.

Sellmeier equation (standard form):

    n(lambda)^2 = 1 + sum_i [ B_i * lambda^2 / (lambda^2 - C_i) ]

with lambda in micrometers and (B1, B2, B3, C1, C2, C3) per glass type.
Coefficients are sourced from refractiveindex.info (SCHOTT catalog data)
and recorded with their source in data/glass_catalog/, not hand-typed
from memory -- see the module's data file for citations.
"""

import json
import math
import os
from dataclasses import dataclass

import numpy as np


@dataclass
class SellmeierGlass:
    """A glass type defined by its Sellmeier coefficients."""

    name: str
    B1: float
    B2: float
    B3: float
    C1: float
    C2: float
    C3: float

    def index_at(self, wavelength_um: float) -> float:
        """Refractive index at the given wavelength (micrometers)."""
        lam2 = wavelength_um * wavelength_um
        n2 = 1.0
        n2 += self.B1 * lam2 / (lam2 - self.C1)
        n2 += self.B2 * lam2 / (lam2 - self.C2)
        n2 += self.B3 * lam2 / (lam2 - self.C3)
        return math.sqrt(n2)


_CATALOG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "glass_catalog")


def load_glass_catalog(path: str = _CATALOG_DIR) -> dict:
    """Load named glasses (e.g. "N-BK7") from data/glass_catalog/*.json."""
    catalog = {}
    for fname in sorted(os.listdir(path)):
        if not fname.endswith(".json"):
            continue
        with open(os.path.join(path, fname)) as f:
            entry = json.load(f)
        catalog[entry["name"]] = SellmeierGlass(
            name=entry["name"],
            B1=entry["B1"], B2=entry["B2"], B3=entry["B3"],
            C1=entry["C1"], C2=entry["C2"], C3=entry["C3"],
        )
    return catalog


# Standard reference wavelengths for reporting/validation (nanometers,
# Fraunhofer line designations -- F=486.1nm, d=587.6nm, C=656.3nm --
# commonly used for Abbe-number-style chromatic aberration reporting).
FRAUNHOFER_F_UM = 0.4861
FRAUNHOFER_D_UM = 0.5876
FRAUNHOFER_C_UM = 0.6563


# g line (435.8 nm), used for the partial dispersion P_gF.
FRAUNHOFER_G_UM = 0.43583

# exact line wavelengths used to define catalog nd, vd, P_gF (d: He 587.5618 nm,
# F: H 486.1327 nm, C: H 656.2725 nm, g: Hg 435.8343 nm)
_LINE_D, _LINE_F, _LINE_C, _LINE_G = 0.5875618, 0.4861327, 0.6562725, 0.4358343


def normal_line_pgf(vd: float) -> float:
    """P_gF of a "normal" glass with Abbe number vd: the SCHOTT normal line
    through the reference glasses K7 and F2, P_gF = 0.6438 - 0.001682 vd
    (SCHOTT TIE-29, "Refractive index and dispersion"). Anomalous-dispersion
    (ED / fluorite-like) glasses lie above it by Delta P_gF."""
    return 0.6438 - 0.001682 * vd


@dataclass
class ModelGlass:
    """Glass known only by its catalog numbers -- what lens patents tabulate:
    nd, vd and optionally theta_gF (= P_gF). The index is Conrady's dispersion
    formula n(lambda) = A + B/lambda + C/lambda^3.5 (lambda in um; Conrady,
    MNRAS 1904; see Kingslake, "Lens Design Fundamentals") with A, B, C solved
    exactly from

        n(d) = nd,   n(F) - n(C) = (nd - 1)/vd,   n(g) - n(F) = P_gF (n(F) - n(C))

    i.e. the model reproduces nd, vd and P_gF identically; with P_gF it
    fixes the secondary spectrum, the quantity that separates ED glasses from
    ordinary crowns. Without pgf the normal line (normal_line_pgf) is used.
    Checked against SCHOTT Sellmeier data for the glasses in
    data/glass_catalog (tests/test_paraxial.py): |dn| < 1e-5 (crowns) to
    ~6e-5 (dense flints) over g..C (436-656 nm), up to ~2e-4 at 400 nm --
    Conrady fits 5-30x better than a 3-term Cauchy form here. Visible only."""

    nd: float
    vd: float
    pgf: float = None
    name: str = ""

    def __post_init__(self):
        p = self.pgf if self.pgf is not None else normal_line_pgf(self.vd)
        dfc = (self.nd - 1.0) / self.vd
        def row(lam):
            return [1.0, lam ** -1, lam ** -3.5]
        a = np.array([row(_LINE_D),
                       np.subtract(row(_LINE_F), row(_LINE_C)),
                       np.subtract(row(_LINE_G), row(_LINE_F))])
        b = np.array([self.nd, dfc, p * dfc])
        self._abc = tuple(float(v) for v in np.linalg.solve(a, b))
        if not self.name:
            self.name = f"{self.nd:.5f}/{self.vd:.2f}"

    def index_at(self, wavelength_um: float) -> float:
        a, b, c = self._abc
        return a + b / wavelength_um + c * wavelength_um ** -3.5
