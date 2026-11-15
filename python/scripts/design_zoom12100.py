"""Stand-in design: 12-100 mm f/4 constant-aperture extending standard zoom
(spec of the Olympus M.Zuiko 12-100mm f/4 IS PRO: 84 deg diagonal at the wide
end, close focus 0.15 m wide / 0.45 m tele). NOT the production prescription
-- designed here to the same specification.

Layout from a thin-lens zoom solve: G1 + (f ~ 80, extends), G2 - (f ~ -12),
stop + G3 + , G4 + (G3/G4 travel almost together), G5 - (inner focus group),
G6 + (fixed field group). ED crowns in G1/G3/G4, aspheres in G2, G3, G5.

Run: python scripts/design_zoom12100.py [out.json]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from standin_common import (ASP, ASP2, BSM, COVER, FPL, FPM, LAH, LAH2, LAL, SF, TIH, TIM,  # noqa: E402
                            assemble, finish, run_stages)
from optics.imaging.design import Variable, fit_back_focus, group_surfaces  # noqa: E402
from optics.imaging.prescription import Lens, LensState  # noqa: E402

EFL = [12.0, 35.0, 100.0]


def start_spec():
    g1 = group_surfaces(1 / 74.1, [dict(g=TIH, share=-0.8, X=-2.0, t=1.5),
                                 dict(g=FPL, share=1.3, cemented=True, t=6.5),
                                 dict(g=LAL, share=0.5, X=-1.2, t=4.0)], "D1", air=0.2)
    g2 = group_surfaces(-1 / 10.91, [dict(g=LAH2, share=0.5, X=-1.8, t=1.2, asph_back=True),
                                     dict(g=LAH, share=0.7, X=0.0, t=1.0),
                                     dict(g=TIH, share=-0.2, X=-0.6, t=2.8)], "D2", air=1.5)
    g3 = group_surfaces(1 / 21.93, [dict(g=ASP2, share=0.5, X=-0.3, t=3.0, asph_front=True),
                                    dict(g=FPL, share=0.85, X=0.0, t=3.5),
                                    dict(g=TIH, share=-0.35, cemented=True, t=0.9)], "D3", air=0.3)
    g4 = group_surfaces(1 / 39.97, [dict(g=SF, share=-0.7, X=0.5, t=0.9),
                                    dict(g=FPM, share=1.2, cemented=True, t=4.0),
                                    dict(g=LAL, share=0.5, X=-0.5, t=2.5)], "D4", air=0.3)
    g5 = group_surfaces(-1 / 26.03, [dict(g=ASP, share=1.25, X=0.4, t=1.0, asph_back=True),
                                     dict(g=TIM, share=-0.25, X=0.0, t=1.8)], "D5", air=0.4)
    g6 = group_surfaces(1 / 59.91, [dict(g=LAH, share=1.3, X=-0.5, t=3.5),
                                    dict(g=TIM, share=-0.3, X=1.0, t=1.0)], 14.0, air=1.0)
    # thin-lens layout (standin_common.solve_thin_layout: EFL, back focus,
    # bundle sizes <= 31/15/11/11/10/11 mm; stop before G3)
    d4 = [3.01, 5.21, 7.61]
    s, gaps = assemble([g1, g2, g3, g4, g5, g6], [74.1, -10.91, 21.93, 39.97, -26.03, 59.91],
                       ["D1", "D2", "D3", "D4", "D5"],
                       [[3.6, 26.74, 46.04], [32.46, 19.39, 11.6], [10.0, 24.41, 38.83], d4,
                        [16.0 - v for v in d4]], bf_thin=16.0, stop_before_group=2, stop_d=1.0)
    return {
        "id": "zoom_12-100_f4",
        "name": "12-100 mm f/4 extending standard zoom (stand-in design)",
        "models_lens": "Olympus M.Zuiko Digital ED 12-100mm f/4.0 IS PRO",
        "source": {"type": "stand-in design", "script": "python/scripts/design_zoom12100.py",
                   "notes": "Designed in this repo to the published spec; not the production prescription."},
        "disclaimer": "Stand-in design to the lens's published specification, not the manufacturer's "
                      "prescription. Aberrations are representative of the lens type only.",
        "conic_convention": "k",
        "sensor_mm": [17.3, 13.0],
        "min_focus_mm": [150.0, 450.0],
        "surfaces": s,
        "zoom": {"efl": EFL, "fno": [4.0, 4.0, 4.0],
                 "gaps": gaps},
        "focus": {"group": {"D4": 1.0, "D5": -1.0},
                  "note": "inner focus: G5 moves toward the sensor for close objects"},
    }


def variables(spec):
    v = []
    n = len(spec["surfaces"])
    for i, row in enumerate(spec["surfaces"]):
        if row.get("stop") or i >= n - 2:
            continue
        v.append(Variable(("surfaces", i, "r"), lo=-0.25, hi=0.25, kind="curv", scale=0.01))
        if not isinstance(row["d"], str) and i < n - 3:
            glass = "nd" in row
            v.append(Variable(("surfaces", i, "d"), lo=0.7 if glass else 0.1, hi=10.0))
        for key in ("A4", "A6"):
            if key in (row.get("asph") or {}):
                sc = 1e-5 if key == "A4" else 1e-8
                v.append(Variable(("surfaces", i, "asph", key), lo=-1e3 * sc, hi=1e3 * sc, scale=sc))
    for g in ("D1", "D2", "D3"):
        for j in range(3):
            # D3 hard-bounded: G3 and G4 collide at the wide end otherwise
            v.append(Variable(("zoom", "gaps", g, j), lo=2.0 if g == "D3" else 0.3, hi=90.0))
    # the fixed air space in front of the cover glass (back focus), so image
    # drift is not absorbed by the focus group alone
    v.append(Variable(("surfaces", n - 3, "d"), lo=8.0, hi=30.0))
    return v


GROUPS = [
    {"name": "G1 positive front group", "surfaces": [0, 4],
     "role": "Positive front group (the collector). Its spacing to the negative G2 grows from wide to "
             "tele, which is the main zooming action, and the lens extends as it moves out. At the tele end the "
             "marginal ray is high in this group and the long focal length magnifies its colour error, so it "
             "uses an ED/flint cemented doublet plus a lanthanum crown."},
    {"name": "G2 negative variator", "surfaces": [5, 10],
     "role": "Strongly negative variator. The changing spacings to G1 in front and G3 behind change the "
             "focal length. Its strong "
             "negative power creates distortion and astigmatism at the wide end; the aspheric surface on its "
             "first element controls them."},
    {"name": "G3 stop and main positive group", "surfaces": [11, 16],
     "role": "Aperture stop and the main converging (relay) group just behind it. The axial beam is widest "
             "here, so this group, with an aspheric front element and an ED/flint doublet, carries most of "
             "the spherical-aberration and axial-colour correction."},
    {"name": "G4 second positive group", "surfaces": [17, 21],
     "role": "Second positive group. It shares the positive power with G3 so neither must be very strong, "
             "and with its own crown/flint pair it trims the colour and field curvature left by G3."},
    {"name": "G5 focus group", "surfaces": [22, 25],
     "role": "Focus group, and the zoom compensator: a light negative pair. Its position changes with zoom "
             "to keep the image on the sensor, and it moves further toward the sensor to focus closer. Being "
             "light lets the motor move it fast; focusing inside the lens keeps the front still."},
    {"name": "G6 rear group", "surfaces": [26, 29],
     "role": "Fixed rear group in front of the sensor. It flattens the field and sets the exit pupil far from "
             "the sensor, so the chief rays meet the sensor at modest angles."},
    {"name": "Sensor stack", "surfaces": [30, 31], "role": "Cover glass and filters in front of the sensor."},
]
VIGNETTING = {0.8: 0.9, 1.0: 0.75}
BASE = dict(efl=EFL, vignetting=VIGNETTING, max_cra_deg=28.0, max_distortion=0.10, max_length=165.0,
            min_gaps={"D2": 1.0, "D3": 2.0, "D4": 0.8, "D5": 0.8}, focus_room=True)


def main(out=None, resume=False):
    spec = fit_back_focus(start_spec(), len(start_spec()["surfaces"]) - 3)
    lens = Lens(spec)
    efls = [lens.configure(LensState(zoom=z)).first.efl for z in (0.0, 0.5, 1.0)]
    print("start EFL", [round(e, 2) for e in efls])
    coarse = dict(rel_fields=(0.0, 0.5, 0.8, 1.0), field_weights=(1.0, 1.0, 1.0, 0.7), pupil_arms=8)
    stages = [(0.3, 8.0, 50, coarse), (0.45, 6.7, 60, coarse), (0.6, 5.6, 60, coarse),
              (0.75, 5.0, 80, coarse), (0.9, 4.5, 80, coarse),
              (1.0, 4.0, 100, coarse), (1.0, 4.0, 150, {}),
              (1.0, 4.0, 120, dict(focus_states=((0, "min", 0.5), (2, "min", 0.5))))]
    if "--from" in sys.argv:      # continue from a given checkpoint at a given stage
        import json
        k = sys.argv.index("--from")
        with open(sys.argv[k + 1], encoding="utf8") as f:
            spec = json.load(f)
        stages = stages[int(sys.argv[k + 2]):]
        resume = False
    if resume:                    # continue from the stage-1 checkpoint
        import json
        from optics.imaging.prescription import LENS_DIR
        with open(os.path.join(LENS_DIR, "_checkpoints", "12-100_stage1.json"), encoding="utf8") as f:
            spec = json.load(f)
    spec["design_vignetting"] = VIGNETTING
    spec["groups"] = GROUPS
    p = run_stages(spec, variables, BASE, stages, "12-100")
    finish(p, "zoom_12-100_f4", out)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--from" in sys.argv:
        args = []
    main(args[0] if args else None, resume="--resume" in sys.argv)
