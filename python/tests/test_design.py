"""Lens-design helpers: thin-to-thick group conversion, back-focus fitting,
the aimed pupil model, design vignetting."""

import math

import numpy as np

from optics.imaging.design import (_group_paraxial, _launch, _pupil_maps, fit_back_focus, group_surfaces,
                                   thick_groups, thin_system, vignetting_factor)
from optics.imaging.prescription import Lens, LensState
from optics.raytrace import trace_bundle

CROWN = dict(nd=1.51680, vd=64.17)
FLINT = dict(nd=1.62004, vd=36.37)


def test_thin_system_two_lens_formula():
    f1, f2, d = 50.0, -80.0, 10.0
    efl, bfl = thin_system([1 / f1, 1 / f2], [d])
    phi = 1 / f1 + 1 / f2 - d / (f1 * f2)
    assert math.isclose(efl, 1 / phi, rel_tol=1e-12)
    assert math.isclose(bfl, (1 - d / f1) / phi, rel_tol=1e-12)


def test_thick_groups_hit_target_focal_lengths():
    g1 = group_surfaces(1 / 60.0, [dict(g=FLINT, share=-0.8, X=-1.5, t=1.5),
                                   dict(g=CROWN, share=1.8, cemented=True, t=5.0)], "D1")
    g2 = group_surfaces(-1 / 25.0, [dict(g=CROWN, share=1.0, X=0.0, t=1.2)], 30.0)
    thick_groups([g1, g2], [60.0, -25.0])
    assert math.isclose(_group_paraxial(g1)[0], 60.0, rel_tol=1e-6)
    assert math.isclose(_group_paraxial(g2)[0], -25.0, rel_tol=1e-6)


def _toy_spec():
    g = group_surfaces(1 / 50.0, [dict(g=FLINT, share=-0.8, X=-1.5, t=1.5),
                                  dict(g=CROWN, share=1.8, cemented=True, t=5.0)], 40.0)
    rows = [{"r": "inf", "d": 2.0, "stop": True}] + g + [{"r": "inf", "d": 1.0}]
    rows[-2]["d"] = "BF"
    return {"id": "toy", "name": "toy", "conic_convention": "k", "sensor_mm": [12.0, 9.0],
            "min_focus_mm": 500.0, "surfaces": rows,
            "zoom": {"efl": [50.0], "fno": [5.6], "gaps": {"BF": [40.0]}},
            "focus": {"group": {"BF": 1.0}}}


def test_fit_back_focus_puts_nominal_focus_on_sensor():
    spec = _toy_spec()
    spec["surfaces"][-2]["d"] = 30.0          # make the back gap a fixed number to fit
    spec["focus"] = {"group": {}}
    spec["zoom"]["gaps"] = {}
    fitted = fit_back_focus(spec, len(spec["surfaces"]) - 2)
    lens = Lens(fitted)
    assert abs(lens._focus_residual(0.0, 0.0, None, 0.5876)) < 1e-9


def test_pupil_map_lands_rays_on_requested_stop_points():
    lens = Lens(_toy_spec())
    cfg = lens.configure(LensState())
    for field in (math.radians(5.0), np.array([0.0, -30.0, -400.0])):
        m = _pupil_maps(cfg, [field])[0]
        assert m is not None
        pts = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, -0.6], [0.4, 0.4]])
        o, d = _launch(cfg, field, pts, m)
        b = trace_bundle(o, d, 0.5876, cfg.system)
        hit = b.points[cfg.stop_index + 1][:, :2] / cfg.stop_radius
        assert np.allclose(hit, pts, atol=2e-3)       # second-order model, stop in front: near exact


def test_vignetting_factor_interpolates_from_one_on_axis():
    table = {"0.8": 0.9, "1.0": 0.7}
    assert vignetting_factor(table, 0.0) == 1.0
    assert math.isclose(vignetting_factor(table, 0.4), 0.95)
    assert math.isclose(vignetting_factor(table, 0.9), 0.8)
    assert vignetting_factor({}, 0.9) == 1.0
