"""Third-order (Seidel) aberrations, surface by surface.

Two paraxial rays are traced through the configured lens (ynu trace):

* the marginal ray, from the axial object point to the edge of the entrance
  pupil (y, nu), and
* the chief ray, from the edge of the field (paraxial image height = the
  sensor half-diagonal) through the centre of the entrance pupil (ybar, nubar).

At each surface (curvature c, index n before, n' after) with the refraction
invariants A = n (u + y c), Abar = n (ubar + ybar c) and the Lagrange invariant
H = n (ubar y - u ybar), the Seidel sums are (Welford, "Aberrations of Optical
Systems", sec. 8.2-8.6):

    SI   = -A^2 y d(u/n)                spherical aberration
    SII  = -A Abar y d(u/n)             coma
    SIII = -Abar^2 y d(u/n)             astigmatism
    SIV  = -H^2 c d(1/n)                Petzval field curvature
    SV   = Abar/A (SIII + SIV)          distortion
    CI   =  A y d(dn/n)                 axial colour   (dn = n_F - n_C)
    CII  =  Abar y d(dn/n)              lateral colour

with d(x) = x' - x across the surface. An aspheric surface whose sag has the
4th-order term a r^4 beyond that of the sphere (a = A4 + k c^3 / 8) adds

    dSI = 8 a dn y^4,  dSII = 8 a dn y^3 ybar,  dSIII = 8 a dn y^2 ybar^2,
    dSV = 8 a dn y ybar^3                (dn = n' - n; no Petzval term).

The sums convert to the wavefront aberration coefficients at the full
aperture and full field: W040 = SI/8, W131 = SII/2, W222 = SIII/2,
W220 = SIV/4 (Petzval part), W311 = SV/2, W020 (axial colour, F-C) = CI/2,
W111 (lateral colour, F-C) = CII. Here they are given in waves at the d line.
Summed over all surfaces they predict the lens's third-order behaviour;
surface by surface (or element by element) they show which part of the lens
creates an aberration and which part cancels it. Higher orders (5th, 7th...)
are not included, so at f/1.7 or a 100 degree field the totals are only
indicative, while the per-element balance remains meaningful.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM
from .paraxial import trace

TERMS = ("SI", "SII", "SIII", "SIV", "SV", "CI", "CII")
NAMES = {"SI": "spherical", "SII": "coma", "SIII": "astigmatism", "SIV": "Petzval curvature",
         "SV": "distortion", "CI": "axial colour", "CII": "lateral colour"}
WAVE_FACTOR = {"SI": 1 / 8, "SII": 1 / 2, "SIII": 1 / 2, "SIV": 1 / 4, "SV": 1 / 2, "CI": 1 / 2, "CII": 1.0}


@dataclass
class SeidelResult:
    S: dict            # term -> (M,) per-surface sums (mm), asphere part included
    S_asph: dict       # term -> (M,) aspheric part only
    y: np.ndarray      # marginal-ray heights at the surfaces
    ybar: np.ndarray   # chief-ray heights
    u_last: float      # marginal-ray slope in image space
    n_last: float
    image_height: float
    wavelength_um: float = FRAUNHOFER_D_UM

    def waves(self, term, surfaces=None):
        """Wavefront coefficient (waves) of a term, summed over `surfaces`
        (all surfaces if None)."""
        v = self.S[term] if surfaces is None else self.S[term][list(surfaces)]
        return float(np.sum(v)) * WAVE_FACTOR[term] / (self.wavelength_um * 1e-3)

    def transverse_um(self, term, surfaces=None):
        """Transverse ray aberration (um) at the sensor that this term causes
        for the full-aperture, full-field ray: S / (2 n' u') (tangential
        marginal ray for SI; tangential coma 3 SII; 3 SIII + SIV for the
        tangential field; SV the chief-ray displacement; CI/CII the F-C
        separation)."""
        s = self.S[term] if surfaces is None else self.S[term][list(surfaces)]
        k = {"SI": 1, "SII": 3, "SIII": 3, "SIV": 1, "SV": 1, "CI": 2, "CII": 2}[term]
        return float(k * np.sum(s) / (2 * self.n_last * self.u_last)) * 1e3

    def distortion_fraction(self):
        return self.transverse_um("SV") * 1e-3 / self.image_height


def _fourth_order(spec):
    """Sag coefficient of r^4 beyond the sphere: A4 + k c^3 / 8."""
    c = spec.curvature
    a = 0.0
    for p, v in (spec.asphere or {}).items():
        if int(p) == 4:
            a += float(v)
    return a + spec.conic * c ** 3 / 8.0


def _rays(cfg, ps):
    """Marginal and chief ray starts (y, nu just before the first surface)."""
    fo = cfg.first
    r_ep, z_ep = fo.entrance_pupil_radius, fo.entrance_pupil_z
    s = cfg.object_distance_from_first
    if s is None:
        marg = (r_ep, 0.0)
        chief_unit = (-z_ep, ps.n0)                 # slope 1, aimed at the pupil centre
    else:
        u = r_ep / (s + z_ep)
        marg = (u * s, ps.n0 * u)
        ub = -1.0 / (s + z_ep)                      # unit object height
        chief_unit = (1.0 + ub * s, ps.n0 * ub)
    return marg, chief_unit


def _image_height(ps, y0, nu0):
    y, nu = trace(ps, y0, nu0)
    return y[-1] + ps.t[-1] * nu[-1] / ps.n[-1]


def seidel(cfg, wavelength_um=FRAUNHOFER_D_UM):
    lens = cfg.lens
    ps = cfg.paraxial_at(wavelength_um)
    pF, pC = cfg.paraxial_at(FRAUNHOFER_F_UM), cfg.paraxial_at(FRAUNHOFER_C_UM)
    M = len(ps.c)
    (y0, nu0), (yb0, nub0) = _rays(cfg, ps)
    h_unit = _image_height(ps, yb0, nub0)
    scale = lens.max_image_height / abs(h_unit)
    yb0, nub0 = yb0 * scale, nub0 * scale
    y, nu = trace(ps, y0, nu0)
    yb, nub = trace(ps, yb0, nub0)
    S = {t: np.zeros(M) for t in TERMS}
    Sa = {t: np.zeros(M) for t in TERMS}
    n_before = np.array([ps.index_before(j) for j in range(M)])
    nu_before = np.concatenate([[nu0], nu[:-1]])
    nub_before = np.concatenate([[nub0], nub[:-1]])
    H = nub0 * y0 - nu0 * yb0                       # Lagrange invariant (n u = nu)
    for j in range(M):
        n, n2, c = n_before[j], ps.n[j], ps.c[j]
        u, u2 = nu_before[j] / n, nu[j] / n2
        ub = nub_before[j] / n
        A = n * (u + y[j] * c)
        Ab = n * (ub + yb[j] * c)
        d_un = u2 / n2 - u / n
        d_1n = 1 / n2 - 1 / n
        nFb, nCb = pF.index_before(j), pC.index_before(j)
        d_dn = (pF.n[j] - pC.n[j]) / n2 - (nFb - nCb) / n
        S["SI"][j] = -A * A * y[j] * d_un
        S["SII"][j] = -A * Ab * y[j] * d_un
        S["SIII"][j] = -Ab * Ab * y[j] * d_un
        S["SIV"][j] = -H * H * c * d_1n
        if abs(A) > 1e-12:
            S["SV"][j] = Ab / A * (S["SIII"][j] + S["SIV"][j])
        else:   # A = 0 needs c = 0 (a plane in a collimated beam): the plane-surface limit
            S["SV"][j] = -Ab ** 3 * y[j] * (1 / n2 ** 2 - 1 / n ** 2)
        S["CI"][j] = A * y[j] * d_dn
        S["CII"][j] = Ab * y[j] * d_dn
        spec = lens.surfaces[j]
        if spec.is_aspheric:
            a = _fourth_order(spec)
            k = 8 * a * (n2 - n)
            Sa["SI"][j] = k * y[j] ** 4
            Sa["SII"][j] = k * y[j] ** 3 * yb[j]
            Sa["SIII"][j] = k * y[j] ** 2 * yb[j] ** 2
            Sa["SV"][j] = k * y[j] * yb[j] ** 3
            for t in ("SI", "SII", "SIII", "SV"):
                S[t][j] += Sa[t][j]
    return SeidelResult(S=S, S_asph=Sa, y=y, ybar=yb, u_last=nu[-1] / ps.n[-1], n_last=ps.n[-1],
                        image_height=lens.max_image_height, wavelength_um=wavelength_um)
