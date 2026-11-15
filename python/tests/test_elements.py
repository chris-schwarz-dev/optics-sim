"""Element descriptions: power bookkeeping, cemented components, groups."""

import math

import pytest

from optics.imaging.elements import describe
from optics.imaging.paraxial import image_distance
from optics.imaging.prescription import Lens, LensState

CROWN = dict(nd=1.5168, vd=64.17)
FLINT = dict(nd=1.62004, vd=36.37)
ED = dict(nd=1.497, vd=81.54, glass="ED (fluor crown)")


def two_group():
    """Negative singlet, gap D1, stop, cemented positive doublet, back focus
    (the back-focus table entry is the paraxial infinity focus)."""
    spec = {
        "id": "t", "name": "t", "conic_convention": "k", "sensor_mm": [17.3, 13.0], "min_focus_mm": 2000.0,
        "surfaces": [{"r": -200.0, "d": 2.0, **FLINT}, {"r": 40.0, "d": "D1"},
                     {"r": "inf", "d": 1.0, "stop": True},
                     {"r": 30.0, "d": 5.0, **ED}, {"r": -25.0, "d": 1.5, **FLINT}, {"r": -90.0, "d": "BF"}],
        "zoom": {"efl": [60.0], "fno": [5.6], "gaps": {"D1": [20.0], "BF": [60.0]}},
        "focus": {"group": {"BF": 1.0}},
    }
    lens = Lens(spec)
    ps = lens._paraxial({"D1": 20.0, "BF": 0.0}, 0.5875618)
    spec["zoom"]["gaps"]["BF"] = [image_distance(ps, None)]
    return Lens(spec)


def test_power_shares_add_up_to_the_whole_lens():
    d = describe(two_group().configure(LensState()))
    assert sum(e.power_share for e in d.elements) == pytest.approx(1.0, abs=1e-9)


def test_cemented_pair_is_one_component_and_groups_split_at_gaps():
    d = describe(two_group().configure(LensState()))
    assert [e.number for e in d.elements] == [1, 2, 3]
    assert d.elements[1].cemented_with == [3] and d.elements[0].cemented_with == []
    assert [c.elements for c in d.components] == [[1], [2, 3]]
    assert [g.elements for g in d.groups] == [[1], [2, 3]]
    assert d.elements[1].glass_class.startswith("ED")
    assert d.elements[0].shape == "negative biconcave"
    # component contributions add up to the whole-lens Seidel totals
    for t, total in d.totals.items():
        assert sum(c.values[t] for c in d.components) == pytest.approx(total, rel=1e-9, abs=1e-12)


def test_focus_motion_is_reported_for_the_moving_group():
    lens = two_group()
    d = describe(lens.configure(LensState()))
    g1, g2 = d.groups
    assert g1.focus_travel_mm < 0 and g2.focus_travel_mm < 0     # unit focus: everything moves forward
    assert math.isclose(g1.focus_travel_mm, g2.focus_travel_mm, rel_tol=1e-9)
