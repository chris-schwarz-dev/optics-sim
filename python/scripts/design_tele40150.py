"""Stand-in design: 40-150 mm f/2.8 constant-aperture internal-zoom tele
(spec of the Olympus M.Zuiko 40-150mm f/2.8 PRO: fixed length, internal
focusing, close focus 0.7 m over the whole range). NOT the production
prescription -- designed here to the same specification.

Layout from a thin-lens zoom solve with bundle-size limits
(standin_common.solve_thin_layout): G1 + (fixed, f ~ 109), G2 - (variator),
stop + G3 + (compensator), G4 - (fixed, weak), G5 - (light focus group,
moves for focus and for zoom tracking), G6 (weak, fixed). Super-ED / ED crowns in G1 and
G3 for the secondary spectrum, three aspheres.

Run: python scripts/design_tele40150.py [out.json]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from standin_common import (ASP, ASP2, BSM, COVER, FPL, FPL53, FPM, LAH, LAH2, SF, TIH, TIM,  # noqa: E402
                            assemble, finish, run_stages)
from optics.imaging.design import Variable, fit_back_focus, group_surfaces  # noqa: E402
from optics.imaging.prescription import Lens, LensState  # noqa: E402

EFL = [40.0, 77.5, 150.0]


def start_spec():
    g1 = group_surfaces(1 / 108.92, [dict(g=TIH, share=-0.75, X=-1.6, t=2.2),
                                  dict(g=FPL53, share=1.25, cemented=True, t=7.5),
                                  dict(g=FPL, share=0.5, X=-0.9, t=5.0)], "D1", air=0.3)
    g2 = group_surfaces(-1 / 28.0, [dict(g=LAH2, share=0.55, X=-1.5, t=1.2),
                                  dict(g=LAH, share=0.95, X=0.0, t=1.2),
                                  dict(g=TIH, share=-0.5, cemented=True, t=2.8)], "D2", air=2.0)
    g3 = group_surfaces(1 / 25.77, [dict(g=ASP2, share=0.55, X=0.2, t=4.5, asph_front=True),
                                   dict(g=FPL, share=0.85, X=-0.2, t=5.0),
                                   dict(g=TIH, share=-0.4, cemented=True, t=1.2)], "D3", air=0.3)
    # weak negative achromat: crown negative (share 1.72), flint positive (-0.72)
    g4 = group_surfaces(-1 / 129.79, [dict(g=BSM, share=1.72, X=0.0, t=1.2),
                                      dict(g=SF, share=-0.72, cemented=True, t=3.0)], "D4")
    g5 = group_surfaces(-1 / 35.0, [dict(g=ASP, share=1.0, X=-0.6, t=1.2, asph_back=True)], "D5")
    # weak negative field group: positive + negative element
    g6 = group_surfaces(-1 / 389.65, [dict(g=LAH, share=-4.0, X=-0.2, t=4.0, asph_front=True),
                                      dict(g=TIM, share=5.0, X=1.0, t=1.2)], 15.0, air=1.5)
    # thin-lens layout (standin_common.solve_thin_layout: EFL, back focus,
    # constant length, bundle sizes <= 37/22/17/14/11/11 mm; stop before G3)
    d4 = [5.90, 5.19, 5.58]
    s, gaps = assemble([g1, g2, g3, g4, g5, g6], [108.92, -28.0, 25.77, -129.79, -35.0, -389.65],
                       ["D1", "D2", "D3", "D4", "D5"],
                       [[16.04, 34.57, 50.03], [51.32, 28.66, 9.29], [17.64, 21.78, 25.68], d4,
                        [16.0 - v for v in d4]], bf_thin=18.0, stop_before_group=2)
    return {
        "id": "tele_40-150_f28",
        "name": "40-150 mm f/2.8 internal-zoom tele (stand-in design)",
        "models_lens": "Olympus M.Zuiko Digital ED 40-150mm f/2.8 PRO",
        "source": {"type": "stand-in design", "script": "python/scripts/design_tele40150.py",
                   "notes": "Designed in this repo to the published spec; not the production prescription."},
        "disclaimer": "Stand-in design to the lens's published specification, not the manufacturer's "
                      "prescription. Aberrations are representative of the lens type only.",
        "conic_convention": "k",
        "sensor_mm": [17.3, 13.0],
        "min_focus_mm": 700.0,
        "surfaces": s,
        "zoom": {"efl": EFL, "fno": [2.8, 2.8, 2.8],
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
        v.append(Variable(("surfaces", i, "r"), lo=-0.2, hi=0.2, kind="curv", scale=0.01))
        if not isinstance(row["d"], str) and i < n - 3:
            glass = "nd" in row
            v.append(Variable(("surfaces", i, "d"), lo=0.8 if glass else 0.1, hi=12.0))
        for key in ("A4", "A6"):
            if key in (row.get("asph") or {}):
                sc = 1e-6 if key == "A4" else 1e-9
                v.append(Variable(("surfaces", i, "asph", key), lo=-1e3 * sc, hi=1e3 * sc, scale=sc))
    for g in ("D1", "D2", "D3"):
        for j in range(3):
            v.append(Variable(("zoom", "gaps", g, j), lo=0.3, hi=90.0))
    # the fixed air space in front of the cover glass (back focus), so image
    # drift is not absorbed by the focus group alone
    v.append(Variable(("surfaces", n - 3, "d"), lo=8.0, hi=30.0))
    return v


GROUPS = [
    {"name": "G1 positive front group", "surfaces": [0, 4],
     "role": "Large positive front group, fixed in position: the overall length does not change when zooming "
             "(the sum of the zoom gaps is held constant). At 150 mm f/2.8 the beam is over 50 mm wide here "
             "and the marginal ray is high, so this group dominates axial colour; its super-ED and ED fluor "
             "crowns, against a dense flint, keep the secondary spectrum (residual colour fringing) small."},
    {"name": "G2 negative variator", "surfaces": [5, 9],
     "role": "Negative variator. Its changing spacings to G1 in front and to the stop behind change the "
             "focal length."},
    {"name": "G3 stop and main positive group", "surfaces": [10, 15],
     "role": "Aperture stop and the main converging group behind it. With the widest axial beam, its "
             "aspheric front element and ED/flint doublet correct spherical aberration and axial colour."},
    {"name": "G4 weak trim group", "surfaces": [16, 18],
     "role": "Weak cemented pair from a crown and a dense flint: little power, used to trim "
             "lateral colour and field curvature."},
    {"name": "G5 focus group", "surfaces": [19, 20],
     "role": "Focus group, and the zoom compensator: a single light negative lens with an aspheric surface. "
             "Its position changes with zoom to keep the image on the sensor, and it moves toward the sensor "
             "to focus closer. One small element is quick for the focus motor to move."},
    {"name": "G6 rear group", "surfaces": [21, 24],
     "role": "Fixed rear group: an aspheric positive element and a negative flint flatten the field and "
             "control the chief-ray angle on the sensor."},
    {"name": "Sensor stack", "surfaces": [25, 26], "role": "Cover glass and filters in front of the sensor."},
]
VIGNETTING = {0.8: 0.9, 1.0: 0.75}
BASE = dict(efl=EFL, vignetting=VIGNETTING, max_cra_deg=25.0, max_distortion=0.03, max_length=185.0,
            min_gaps={"D4": 0.8, "D5": 0.8}, const_sums=[("D1", "D2", "D3")],
            min_glass_edge=1.0)


def main(out=None, resume=False):
    spec = fit_back_focus(start_spec(), len(start_spec()["surfaces"]) - 3)
    lens = Lens(spec)
    efls = [lens.configure(LensState(zoom=z)).first.efl for z in (0.0, 0.5, 1.0)]
    print("start EFL", [round(e, 2) for e in efls])
    coarse = dict(rel_fields=(0.0, 0.5, 0.8, 1.0), field_weights=(1.0, 1.0, 1.0, 0.7), pupil_arms=8)
    stages = [(0.3, 8.0, 50, coarse), (0.6, 5.6, 60, coarse), (0.75, 4.5, 80, coarse),
              (0.9, 4.0, 80, coarse), (1.0, 3.4, 80, coarse),
              (1.0, 2.8, 100, coarse), (1.0, 2.8, 150, {}),
              (1.0, 2.8, 120, dict(focus_room=True)),
              (1.0, 2.8, 120, dict(focus_room=True, focus_states=((0, "min", 0.5), (2, "min", 0.5))))]
    if resume:                    # continue from the stage-1 checkpoint
        import json
        from optics.imaging.prescription import LENS_DIR
        with open(os.path.join(LENS_DIR, "_checkpoints", "40-150_stage1.json"), encoding="utf8") as f:
            spec = json.load(f)
        stages = stages[1:]
    spec["design_vignetting"] = VIGNETTING
    spec["groups"] = GROUPS
    if "--from" in sys.argv:      # continue from a given checkpoint at a given stage
        import json
        k = sys.argv.index("--from")
        with open(sys.argv[k + 1], encoding="utf8") as f:
            spec = json.load(f)
        stages = stages[int(sys.argv[k + 2]):]
    p = run_stages(spec, variables, BASE, stages, "40-150")
    finish(p, "tele_40-150_f28", out)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--from" in sys.argv:
        args = []
    main(args[0] if args else None, resume="--resume" in sys.argv and "--from" not in sys.argv)
