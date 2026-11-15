"""Seidel (third-order) sums against exact real rays, on slow singlets where
third order dominates: spherical (with and without a conic), coma,
distortion, axial colour."""

import math

import numpy as np
import pytest

from optics.imaging import analysis as A
from optics.imaging.prescription import Lens, LensState
from optics.imaging.rays import Field, launch, sensor_hits
from optics.imaging.seidel import seidel
from optics.materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM

BK7 = dict(nd=1.5168, vd=64.17)


def singlet(stop_d=0.5, k=0.0, fno=8.0):
    """f ~ 100 mm biconvex singlet, stop stop_d in front, 21.6 mm image circle."""
    return Lens({
        "id": "s", "name": "s", "conic_convention": "k", "sensor_mm": [17.3, 13.0], "min_focus_mm": 1000.0,
        "surfaces": [{"r": "inf", "d": stop_d, "stop": True},
                     {"r": 103.4, "d": 4.0, "asph": {"k": k}, **BK7},
                     {"r": -103.4, "d": "BF"}],
        "zoom": {"efl": [100.0], "fno": [fno], "gaps": {"BF": [98.0]}},
        "focus": {"group": {"BF": 1.0}},
    }).configure(LensState())


def _real(cfg, field, pupil_y):
    o, d = launch(cfg, field, [[0.0, p] for p in pupil_y])
    xy, _ = sensor_hits(cfg, o, d, FRAUNHOFER_D_UM)
    return xy[:, 1]


@pytest.mark.parametrize("k", [0.0, -1.0])
def test_spherical_matches_real_marginal_ray(k):
    cfg = singlet(k=k)
    real = _real(cfg, Field(0.0), [1.0])[0] * 1e3
    assert seidel(cfg).transverse_um("SI") == pytest.approx(real, rel=0.03)


def test_conic_changes_spherical_by_the_aspheric_term():
    s0, s1 = seidel(singlet(k=0.0)), seidel(singlet(k=-1.0))
    d_real = (_real(singlet(k=-1.0), Field(0.0), [1.0])[0] - _real(singlet(k=0.0), Field(0.0), [1.0])[0]) * 1e3
    assert s1.transverse_um("SI") - s0.transverse_um("SI") == pytest.approx(d_real, rel=0.05)
    assert np.sum(s0.S_asph["SI"]) == 0.0 and np.sum(s1.S_asph["SI"]) != 0.0


@pytest.mark.parametrize("stop_d", [0.5, 25.0])
def test_coma_and_distortion_match_real_rays(stop_d):
    cfg = singlet(stop_d=stop_d)
    s = seidel(cfg)
    ang = math.atan(cfg.lens.max_image_height / cfg.first.efl)     # paraxial full field
    rho = 0.99
    chief, up, lo = _real(cfg, Field(None, angle=ang), [0.0, rho, -rho])
    coma = ((up + lo) / 2 - chief) / rho ** 2 * 1e3                   # tangential coma
    assert s.transverse_um("SII") == pytest.approx(coma, rel=0.06)
    _, dist = A.distortion(cfg, 3)
    assert s.distortion_fraction() * 100 == pytest.approx(dist[-1], rel=0.03)


def test_axial_colour_matches_paraxial_focus_shift():
    cfg = singlet()
    _, dz = A.longitudinal_colour(cfg, [FRAUNHOFER_F_UM, FRAUNHOFER_C_UM])
    s = seidel(cfg)
    transverse = (dz[0] - dz[1]) * abs(s.u_last)                     # um, F minus C
    assert s.transverse_um("CI") == pytest.approx(transverse, rel=0.03)


def test_petzval_sum_of_thin_singlet():
    cfg = singlet()
    s = seidel(cfg)
    H = cfg.lens.max_image_height * abs(s.u_last)                   # Lagrange invariant in image space
    n = 1.5168
    phi = 1 / cfg.first.efl
    assert abs(np.sum(s.S["SIV"])) == pytest.approx(H * H * phi / n, rel=0.03)
