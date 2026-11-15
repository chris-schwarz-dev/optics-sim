"""Stand-in design: 9 mm f/1.7 ultra-wide prime for Micro Four Thirds
(spec of the Panasonic Leica DG Summilux 9mm f/1.7: 100 deg diagonal field,
close focus 9.5 cm / 0.25x). NOT the production prescription -- a design made
here to the same specification, so the simulator has a realistic lens of
this type until patent data is available.

Form: retrofocus (negative front group, stop, positive rear group), three
aspheric surfaces (front negative meniscus, last element), ED crowns in the
rear achromatizing doublets, floating focus: the optical block moves forward
and one inner air gap changes in proportion (ratio optimized together with
the lens for infinity and the 9.5 cm / 0.25x close-focus state).

Run: python scripts/design_wide9.py [out.json]
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

sys.path.insert(0, os.path.dirname(__file__))

from standin_common import ASP, ASP2, COVER, FPL, FPM, LAH, LAL, SF, TIH, finish, run_stages  # noqa: E402
from optics.imaging.design import Variable, scale_spec  # noqa: E402
from optics.imaging.prescription import LENS_DIR, Lens, LensState  # noqa: E402


def surf(r, d, g=None, **kw):
    row = {"r": r, "d": d}
    if g:
        row.update(g)
    row.update(kw)
    return row


def start_spec():
    s = [
        surf(32.0, 1.4, LAH),                         # 0  L1 neg meniscus
        surf(13.0, 4.5),                              # 1
        surf(30.0, 1.2, ASP, asph={"k": 0.0, "A4": 0.0, "A6": 0.0}),   # 2 L2 asph neg meniscus
        surf(9.5, 4.0, asph={"k": 0.0, "A4": 0.0, "A6": 0.0}),          # 3
        surf(22.0, 3.6, TIH),                         # 4  L3 positive
        surf(-70.0, 3.0),                             # 5
        surf("inf", 2.0, stop=True),                  # 6  stop
        surf(28.0, 0.8, TIH),                         # 7  L4/L5 doublet
        surf(10.5, 3.6, FPM),                         # 8
        surf(-22.0, "DF"),                            # 9  floating gap
        surf(32.0, 3.0, LAL),                         # 10 L6
        surf(-32.0, 0.3),                             # 11
        surf(19.0, 4.2, FPL),                         # 12 L7/L8 doublet
        surf(-12.0, 0.8, SF),                         # 13
        surf(-45.0, 0.3),                             # 14
        surf(40.0, 3.2, ASP2),                        # 15 L9 asph positive
        surf(-24.0, "BF", asph={"k": 0.0, "A4": 0.0, "A6": 0.0}),       # 16
        surf("inf", 2.0, COVER),                      # 17 cover/filter
        surf("inf", 1.0),                             # 18 -> sensor
    ]
    return {
        "id": "wide_9mm_f17",
        "name": "9 mm f/1.7 ultra-wide prime (stand-in design)",
        "models_lens": "Panasonic Leica DG Summilux 9mm f/1.7 ASPH. (H-X09)",
        "source": {"type": "stand-in design", "script": "python/scripts/design_wide9.py",
                   "notes": "Designed in this repo to the published spec; not the production prescription."},
        "disclaimer": "Stand-in design to the lens's published specification, not the manufacturer's "
                      "prescription. Aberrations are representative of the lens type only.",
        "conic_convention": "k",
        "sensor_mm": [17.3, 13.0],
        "min_focus_mm": 95.0,
        "surfaces": s,
        "zoom": {"efl": [9.0], "fno": [1.7], "gaps": {"BF": [12.5], "DF": [0.3]}},
        "focus": {"group": {"BF": 1.0, "DF": 0.0},
                  "note": "floating focus: the block moves forward, gap DF changes in proportion"},
        "design_vignetting": VIGNETTING,
    }


def variables(spec):
    v = []
    for i, row in enumerate(spec["surfaces"]):
        if row.get("stop") or i >= 17:
            continue
        v.append(Variable(("surfaces", i, "r"), lo=-0.25, hi=0.25, kind="curv", scale=0.01))
    for i, row in enumerate(spec["surfaces"][:16]):
        if isinstance(row["d"], str):
            continue
        glass = "nd" in row
        v.append(Variable(("surfaces", i, "d"), lo=0.7 if glass else 0.1, hi=8.0))
    v.append(Variable(("focus", "group", "DF"), lo=-0.8, hi=0.8))
    v.append(Variable(("zoom", "gaps", "DF", 0), lo=0.1, hi=6.0))
    for i in (2, 3, 16):
        v.append(Variable(("surfaces", i, "asph", "A4"), lo=-1e-3, hi=1e-3, scale=1e-5))
        v.append(Variable(("surfaces", i, "asph", "A6"), lo=-1e-5, hi=1e-5, scale=1e-7))
    return v


GROUPS = [
    {"name": "G1 front negative group (E1-E3)", "surfaces": [0, 5],
     "role": "The diverging front of the retrofocus (inverted telephoto) layout. Its negative menisci take in "
             "the very wide field and hand the rest of the lens a much narrower bundle, and they move the rear "
             "principal plane behind the glass, so the lens can sit far from the sensor (long back focus) "
             "although its focal length is only 9 mm. The menisci are bent around the stop so the steep field "
             "rays meet them nearly at normal incidence. This group creates most of the barrel distortion; "
             "the aspheric E2 limits it."},
    {"name": "G2 floating doublet (E4-E5)", "surfaces": [6, 9],
     "role": "Aperture stop and the first cemented doublet. When focusing close, the air gap behind it (DF) "
             "closes while the whole lens moves forward (floating focus): changing the spacing re-balances "
             "field curvature and astigmatism, which a wide-angle lens loses badly at close range if it "
             "only moves as one block."},
    {"name": "G3 rear positive group (E6-E9)", "surfaces": [10, 16],
     "role": "The converging main group that forms the image. Its ED/flint cemented doublet corrects axial "
             "and lateral colour; the aspheric last element flattens the field and keeps the chief rays "
             "from striking the sensor at steep angles (digital sensors lose light at oblique incidence)."},
    {"name": "Sensor stack", "surfaces": [17, 18],
     "role": "Cover glass and filters in front of the sensor."},
]
VIGNETTING = {0.8: 0.9, 1.0: 0.7}
BASE = dict(efl=[9.0], max_length=72.0, max_cra_deg=28.0, max_distortion=0.08, distortion_weight=300.0,
            min_gaps={"BF": 11.5, "DF": 0.1}, vignetting=VIGNETTING)
CLOSE = dict(focus_states=((0, "min", 1.0),))


def main(out=None, refine=False):
    if refine:
        with open(os.path.join(LENS_DIR, "wide_9mm_f17.json"), encoding="utf8") as f:
            spec = json.load(f)
        for row in spec["surfaces"]:
            row.pop("sd", None)
        if "DF" not in spec["zoom"]["gaps"]:          # upgrade an older unit-focus result
            spec["surfaces"][9]["d"] = "DF"
            spec["zoom"]["gaps"]["DF"] = [0.3]
            spec["focus"] = {"group": {"BF": 1.0, "DF": 0.0},
                             "note": "floating focus: the block moves forward, gap DF changes in proportion"}
        # pull distortion in gradually: one stiff penalty stalls the solver
        stages = [(1.0, 1.7, 120, dict(CLOSE, max_distortion=d)) for d in (0.16, 0.13, 0.10)]
        stages += [(1.0, 1.7, 250, CLOSE)]
    else:
        spec = start_spec()
        spec = scale_spec(spec, 9.0 / Lens(spec).configure(LensState()).first.efl)
        stages = [(0.3, 4.0, 60, {}), (0.6, 2.8, 80, {}), (0.85, 2.0, 120, {}), (1.0, 1.7, 200, CLOSE),
                  (1.0, 1.7, 300, CLOSE)]
    spec["design_vignetting"] = VIGNETTING
    spec["groups"] = GROUPS
    p = run_stages(spec, variables, BASE, stages, "9mm")
    finish(p, "wide_9mm_f17", out)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else None, refine="--refine" in sys.argv)
