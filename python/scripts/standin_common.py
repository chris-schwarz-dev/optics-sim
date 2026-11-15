"""Shared pieces of the stand-in lens design scripts: glass choices (catalog
nd / vd of common optical glasses, used through materials.ModelGlass) and the
staged optimization driver."""

import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optics.imaging.design import Problem, Targets, size_clear_apertures  # noqa: E402
from optics.imaging.prescription import LENS_DIR, Lens, LensState  # noqa: E402

LAH = dict(nd=1.80400, vd=46.58, glass="lanthanum dense crown")
LAH2 = dict(nd=1.88300, vd=40.76, glass="lanthanum dense flint")
TIH = dict(nd=1.84666, vd=23.78, glass="dense flint")
TIM = dict(nd=1.68893, vd=31.07, glass="flint")
SF = dict(nd=1.80518, vd=25.42, glass="dense flint")
ASP = dict(nd=1.58313, vd=59.38, glass="moldable crown")
ASP2 = dict(nd=1.69350, vd=53.18, glass="moldable lanthanum crown")
FPM = dict(nd=1.59522, vd=67.73, glass="ED (phosphate crown)")
FPL = dict(nd=1.49700, vd=81.54, pgf=0.5375, glass="ED (fluor crown)")
FPL53 = dict(nd=1.43875, vd=94.93, pgf=0.5340, glass="super ED (fluor crown)")
LAL = dict(nd=1.72916, vd=54.68, glass="lanthanum crown")
BSM = dict(nd=1.60311, vd=60.64, glass="barium crown")
COVER = dict(nd=1.51680, vd=64.17, glass="sensor cover / filter stack")


def run_stages(spec, make_vars, base_targets: dict, stages, label=""):
    """stages: list of (field_scale, f_number or None, max_nfev, extra target kwargs)."""
    p = None
    for field, fno, nfev, extra in stages:
        kw = dict(base_targets)
        kw.update(extra)
        t = Targets(field_scale=field, fno_override=fno, **kw)
        p = Problem(spec, make_vars(spec), t)
        t0 = time.time()
        r0 = p.rms_um()
        p.run(max_nfev=nfev)
        lens = Lens(p.spec)
        efls = [round(lens.configure(LensState(zoom=z)).first.efl, 2) for z in p.zooms]
        print(f"{label} field {field:.2f} F/{fno}: merit {r0:.2f} -> {p.rms_um():.2f}  EFL {efls}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        spec = p.spec
        ckpt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "lenses",
                            "_checkpoints")
        os.makedirs(ckpt, exist_ok=True)
        with open(os.path.join(ckpt, f"{label or 'design'}.json"), "w", encoding="utf8") as f:
            json.dump(spec, f, indent=1)
    return p


def finish(p, lens_id, out=None):
    spec = p.spec
    _, det = p.evaluate(p.x0(), detail=True)
    spec = size_clear_apertures(spec)
    out = out or os.path.join(LENS_DIR, f"{lens_id}.json")
    with open(out, "w", encoding="utf8") as f:
        json.dump(spec, f, indent=1)
    print("lengths", [round(x, 1) for x in det["lengths"]], "distortion",
          [round(x, 4) for x in det["distortion"]])
    print("wrote", out)
    return spec


COVER_T, COVER_AIR = 2.0, 1.0


def assemble(groups, thin_f, gap_names, thin_gaps, bf_thin, stop_before_group, stop_d=1.5):
    """Build the surface list and zoom-gap table of a zoom lens from thick
    groups and a thin-lens layout (see design.thick_groups for the gap
    conversion). thin_gaps[k] lists, per zoom position, the thin-lens gap
    between group k and k+1; bf_thin is the thin-lens back focus (air)."""
    from optics.imaging.design import thick_groups
    offs = thick_groups(groups, thin_f)
    rows, gaps = [], {}
    last = len(groups) - 1
    for k, g in enumerate(groups):
        if k == stop_before_group:
            rows.append({"r": "inf", "d": stop_d, "stop": True})
        rows += g
        if k < last:
            name = gap_names[k]
            g[-1]["d"] = name
            corr = -offs[k + 1][0] + offs[k][1] - (stop_d if k + 1 == stop_before_group else 0.0)
            gaps[name] = [round(v + corr, 4) for v in thin_gaps[k]]
        else:
            g[-1]["d"] = bf_thin + offs[k][1] - COVER_T / COVER["nd"] - COVER_AIR
    rows += [{"r": "inf", "d": COVER_T, **COVER}, {"r": "inf", "d": COVER_AIR}]
    return rows, gaps


def solve_thin_layout(efl, fno, bf, half_diag, f0, gaps0, gap_lo, gap_hi, stop_group, max_heights,
                      extra=None, prefs=None, s45=None):
    """Thin-lens zoom layout with first-order size control.

    Groups are thin lenses (powers p), gaps D[k, i] between group k and k+1
    at zoom position i (if s45 is given, the last gap is s45 - D[-1]: a
    focus group floating between two fixed groups). Residuals: EFL and back
    focus per position, plus -- what a usable zoom needs beyond that --
    the bundle size at every group: the paraxial marginal ray (from the
    entrance pupil edge, radius efl / 2N) and the full-field chief ray
    (through the entrance-pupil centre, the image of the stop at
    `stop_group`) must satisfy |y_m| + |y_c| <= max_heights[k]. Without it a
    layout can put the entrance pupil hundreds of mm behind the front lens.
    `extra(p, D)` adds problem-specific residuals; prefs = [(group, f, w)]."""
    from scipy.optimize import least_squares
    from optics.imaging.design import thin_system
    ng = len(f0)
    npos = len(efl)
    nfree = len(gaps0)

    def gaps_of(D, i):
        g = list(D[:, i])
        if s45 is not None:
            g.append(s45 - D[-1, i])
        return g

    def bundle(p, g, i):
        # ABCD from just before G1 to just before the stop group
        m = np.eye(2)
        for k in range(stop_group):
            m = np.array([[1.0, 0.0], [-p[k], 1.0]]) @ m
            m = np.array([[1.0, g[k]], [0.0, 1.0]]) @ m
        a, b = m[0]
        z_ep = b / a
        r_ep = efl[i] / (2 * fno[i])
        th = math.atan(half_diag / efl[i])
        ym, um = r_ep, 0.0
        yc, uc = -math.tan(th) * z_ep, math.tan(th)
        hs = []
        for k in range(ng):
            hs.append(abs(ym) + abs(yc))
            um, uc = um - ym * p[k], uc - yc * p[k]
            if k < ng - 1:
                ym, yc = ym + g[k] * um, yc + g[k] * uc
        return hs, z_ep

    def unpack(x):
        return x[:ng], x[ng:].reshape(nfree, npos)

    def res(x):
        p, D = unpack(x)
        r = []
        for i in range(npos):
            g = gaps_of(D, i)
            f, b = thin_system(p, g)
            r += [10 * (f / efl[i] - 1), (b - bf) / 2]
            hs, _ = bundle(p, g, i)
            r += [max(0.0, h - hm) / 2 for h, hm in zip(hs, max_heights)]
        if extra:
            r += list(extra(p, D))
        for k, fk, w in (prefs or []):
            r.append(w * (1 / p[k] - fk))
        return np.array(r)

    x0 = np.r_[[1 / f for f in f0], np.asarray(gaps0, float).ravel()]
    lo = np.r_[[-1.0] * ng, np.repeat(gap_lo, npos)]
    hi = np.r_[[1.0] * ng, np.repeat(gap_hi, npos)]
    sol = least_squares(res, np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi))
    p, D = unpack(sol.x)
    report = []
    for i in range(npos):
        g = gaps_of(D, i)
        f, b = thin_system(p, g)
        hs, z_ep = bundle(p, g, i)
        report.append(dict(efl=f, bf=b, heights=hs, z_ep=z_ep, gaps=g))
    return 1 / p, D, report, float(np.abs(res(sol.x)).max())
