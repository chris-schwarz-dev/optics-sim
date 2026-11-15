"""Imaging layer: prescription / zoom / focus model, analyses against
closed forms, image simulation invariants. Fixture lenses are built here (no
dependence on the stand-in designs in data/lenses)."""

import math

import numpy as np
import pytest

from optics.diffraction import diffraction_limited_mtf
from optics.imaging import analysis as A
from optics.imaging import image_sim as S
from optics.imaging.prescription import Lens, LensState
from optics.imaging.rays import field_for_height, sensor_hits, launch
from optics.raytrace import effective_focal_length

BK7 = dict(nd=1.51680, vd=64.17)
F2 = dict(nd=1.62004, vd=36.37)


def singlet(sensor=(4.0, 3.0), fno=16.0):
    """Biconvex singlet, stop 0.5 mm in front, f ~ 100 mm, unit focusing."""
    return Lens({
        "id": "singlet", "name": "singlet", "conic_convention": "k", "sensor_mm": list(sensor),
        "min_focus_mm": 1000.0,
        "surfaces": [{"r": "inf", "d": 0.5, "stop": True},
                     {"r": 103.4, "d": 4.0, **BK7},
                     {"r": -103.4, "d": "BF"}],
        "zoom": {"efl": [100.0], "fno": [fno], "gaps": {"BF": [98.0]}},
        "focus": {"group": {"BF": 1.0}},
    })


def two_group_zoom():
    """Negative-lead two-group zoom (thick singlets), stop at G2, unit focusing.
    The back-focus table is computed so each position is in focus at infinity
    with the focus group at its nominal place; the EFL table is the traced one."""
    from optics.imaging.paraxial import ParaxialSystem, first_order, image_distance
    surfaces = [{"r": -200.0, "d": 2.0, **F2}, {"r": 40.0, "d": "D1"},
                {"r": "inf", "d": 1.0, "stop": True},
                {"r": 40.0, "d": 5.0, **BK7}, {"r": -60.0, "d": "BF"}]
    d1 = [60.0, 30.0, 15.0]
    bf, efl = [], []
    for g in d1:
        c = [-1 / 200.0, 1 / 40.0, 0.0, 1 / 40.0, -1 / 60.0]
        n = [F2["nd"], 1.0, 1.0, BK7["nd"], 1.0]
        ps = ParaxialSystem(c=c, t=[2.0, g, 1.0, 5.0, 0.0], n=n, stop=2)
        bf.append(image_distance(ps, None))
        efl.append(first_order(ps, 1.0).efl)
    return Lens({
        "id": "zoom2", "name": "zoom2", "conic_convention": "k", "sensor_mm": [17.3, 13.0],
        "min_focus_mm": 500.0, "surfaces": surfaces,
        "zoom": {"efl": efl, "fno": [5.6, 6.3, 7.1], "gaps": {"D1": d1, "BF": bf}},
        "focus": {"group": {"BF": 1.0}},
    })


# --- prescription -----------------------------------------------------------------

def test_focus_puts_paraxial_image_on_sensor():
    lens = two_group_zoom()
    from optics.imaging.paraxial import image_distance
    for zoom in (0.0, 0.37, 1.0):
        for dist in (None, 2000.0, 500.0):
            cfg = lens.configure(LensState(zoom=zoom, object_distance=dist))
            ps = cfg.paraxial
            s = None if dist is None else dist - cfg.sensor_z
            assert math.isclose(image_distance(ps, s), ps.t[-1], abs_tol=1e-9)


def test_real_ray_efl_matches_paraxial_and_f_number():
    lens = two_group_zoom()
    cfg = lens.configure(LensState(zoom=0.5))
    assert math.isclose(effective_focal_length(cfg.system, height=1e-4), cfg.first.efl, rel_tol=1e-6)
    assert math.isclose(cfg.first.f_number, lens.max_aperture(0.5), rel_tol=1e-9)
    cfg8 = lens.configure(LensState(zoom=0.5, f_number=8.0))
    assert math.isclose(cfg8.first.f_number, 8.0, rel_tol=1e-9)
    # cannot open beyond the maximum aperture
    cfg2 = lens.configure(LensState(zoom=0.5, f_number=1.0))
    assert math.isclose(cfg2.first.f_number, lens.max_aperture(0.5), rel_tol=1e-9)


def test_aimed_rays_hit_requested_stop_points():
    lens = two_group_zoom()
    cfg = lens.configure(LensState(zoom=0.0))
    f = field_for_height(cfg, 8.0)
    pupil = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, -0.9], [0.6, 0.6]])
    o, d = launch(cfg, f, pupil)
    xy, res = sensor_hits(cfg, o, d, 0.5876)
    stop_pts = res.points[cfg.stop_index + 1][:, :2]
    assert np.allclose(stop_pts, pupil * cfg.stop_radius, atol=1e-7)
    assert math.isclose(xy[0, 1], 8.0, abs_tol=1e-5)


# --- analyses against closed forms ----------------------------------------------------

def test_on_axis_mtf_is_diffraction_limited_at_f16():
    lens = singlet()
    cfg = lens.configure(LensState())
    psf, pitch, _ = A.polychromatic_psf(cfg, 0.0, band=((0.5876, 1.0),))
    nu, sag, tan = A.mtf_curves(psf, pitch)
    na = 1 / (2 * cfg.first.working_f_number)
    ref = diffraction_limited_mtf(nu, 0.5876, na)
    m = nu < 80
    assert np.max(np.abs(sag[m] - ref[m])) < 0.02
    assert np.max(np.abs(tan[m] - ref[m])) < 0.02


def test_relative_illumination_follows_cos4_for_stop_at_lens():
    lens = singlet(sensor=(32.0, 24.0), fno=16.0)
    cfg = lens.configure(LensState())
    hs, ri, frac = A.relative_illumination(cfg, rel_fields=[0.0, 0.5, 1.0], n=31)
    for h, r in zip(hs, ri):
        theta = math.atan(h / cfg.first.efl)
        assert abs(r - math.cos(theta) ** 4) < 0.008    # cos^4 is itself approximate here
    assert np.all(frac > 0.999)


def test_relative_illumination_matches_monte_carlo_flux():
    """Independent check: a uniform Lambertian sky has uniform ray density in
    (stop x, y, direction cosines l, m); count rays landing in a small sensor
    box at each field."""
    lens = singlet(sensor=(32.0, 24.0), fno=16.0)
    cfg = lens.configure(LensState())
    rng = np.random.default_rng(0)
    a, f = cfg.stop_radius, cfg.first.efl
    box = 0.25

    def flux(h, n=1_500_000):
        th = field_for_height(cfg, h).angle
        dl = 1.5 * box / f
        l = rng.uniform(-dl, dl, n)
        m = math.sin(th) + rng.uniform(-dl, dl, n)
        d = np.column_stack([l, m, np.sqrt(1 - l * l - m * m)])
        r = a * np.sqrt(rng.uniform(0, 1, n))
        phi = rng.uniform(0, 2 * np.pi, n)
        p = np.column_stack([r * np.cos(phi), r * np.sin(phi), np.zeros(n)])
        xy, _ = sensor_hits(cfg, p - 50 * d, d, 0.5876)
        return np.sum((np.abs(xy[:, 0]) < box / 2) & (np.abs(xy[:, 1] - h) < box / 2))

    hs, ri, _ = A.relative_illumination(cfg, rel_fields=[0.0, 1.0], n=31)
    mc = flux(hs[1]) / flux(0.0)
    assert abs(ri[1] - mc) < 0.006       # MC noise ~0.3%


def test_distortion_zero_on_axis_and_small_for_thin_lens():
    lens = singlet(sensor=(32.0, 24.0))
    cfg = lens.configure(LensState())
    hs, d = A.distortion(cfg, n=6)
    assert d[0] == 0.0
    assert np.all(np.abs(d) < 0.5)      # percent; stop near a thin lens -> little distortion


def test_field_curves_match_coddington_sign():
    lens = singlet(sensor=(32.0, 24.0), fno=16.0)
    cfg = lens.configure(LensState())
    hs, zt, zs = A.field_curves(cfg, rel_fields=[0.0, 1.0])
    assert abs(zt[0]) < 1e-3 and abs(zs[0]) < 1e-3
    # a positive singlet with the stop at the lens: inward-curving field,
    # tangential focus ahead of the sagittal (both in front of the sensor)
    assert zt[1] < zs[1] < 0


def test_lateral_colour_zero_on_axis():
    lens = two_group_zoom()
    cfg = lens.configure(LensState(zoom=0.0, f_number=11.0))
    hs, lc = A.lateral_colour(cfg, n=4)
    for v in lc.values():
        assert abs(v[0]) < 1e-6


# --- image simulation ---------------------------------------------------------------

def test_psf_table_normalised_and_uniform_scene_shows_only_illumination():
    lens = singlet(sensor=(8.0, 6.0), fno=16.0)
    cfg = lens.configure(LensState())
    table = S.psf_table(cfg, 20.0, rel_radii=(0.0, 0.5, 1.0), window_px=7)
    for ch in "RGB":
        assert np.allclose(table.psfs[ch].sum(axis=(1, 2)), 1.0)
    scene = np.full((300, 400, 3), 0.5, dtype=np.float32)
    out, _ = S.render(cfg, scene, width_px=80, table=table, tiles=(3, 4))
    hs, ri, _ = A.relative_illumination(cfg, rel_fields=np.linspace(0, 1, 9))
    centre = out[out.shape[0] // 2, out.shape[1] // 2, 1]
    assert abs(centre - 0.5) < 1e-3
    assert abs(out[0, 0, 1] - 0.5 * ri[-1]) < 0.01
