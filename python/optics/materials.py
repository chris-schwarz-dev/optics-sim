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
