"""Glass dispersion models: refractive index as a function of wavelength.

Sellmeier equation (standard form, see DESIGN.md section 5 for the
"pull coefficients from refractiveindex.info, don't hardcode from memory"
note):

    n(lambda)^2 = 1 + sum_i [ B_i * lambda^2 / (lambda^2 - C_i) ]

with lambda in micrometers and (B1, B2, B3, C1, C2, C3) per glass type.
Cauchy's equation is a simpler, less accurate alternative for cases where
only a two/three-term approximation is available.
"""

from dataclasses import dataclass


@dataclass
class SellmeierGlass:
    """A glass type defined by its Sellmeier coefficients.

    Coefficients must be sourced from refractiveindex.info (or an
    equivalent primary source) and the source recorded alongside the
    catalog entry in data/glass_catalog/ — never hand-typed from memory
    into this class without a citation.
    """

    name: str
    B1: float
    B2: float
    B3: float
    C1: float
    C2: float
    C3: float

    def index_at(self, wavelength_um: float) -> float:
        """Refractive index at the given wavelength (micrometers)."""
        raise NotImplementedError


def load_glass_catalog(path: str) -> dict:
    """Load named glasses (e.g. "N-BK7") from data/glass_catalog/."""
    raise NotImplementedError
