"""Surface tilt / decenter (surfaces.py) and the folded Newtonian that uses
them (systems.newtonian_telescope).
"""

import math

import numpy as np

from optics.materials import FRAUNHOFER_D_UM
from optics.raytrace import OpticalSystem, SurfaceElement, trace_bundle
from optics.surfaces import PlaneSurface
from optics.systems import achromatic_doublet, newtonian_telescope, plano_convex_singlet
from optics.wavefront import compute_wavefront

WL = 0.55


def _mirror(tilt_x=0.0, tilt_y=0.0):
    return OpticalSystem(elements=[SurfaceElement(PlaneSurface(0.0, 50.0, tilt_x=tilt_x, tilt_y=tilt_y), True)])


def test_45_degree_flat_folds_beam_sideways():
    res = trace_bundle([[0, 0, -10.0]], [[0, 0, 1.0]], WL, _mirror(tilt_y=math.pi / 4))
    # a +z beam on a flat tilted +45 deg about y leaves along -x (and +x for a -z beam,
    # which is how the Newtonian secondary is oriented)
    assert np.allclose(res.final_dir[0], [-1, 0, 0], atol=1e-12)
    res = trace_bundle([[0, 0, 10.0]], [[0, 0, -1.0]], WL, _mirror(tilt_y=math.pi / 4))
    assert np.allclose(res.final_dir[0], [1, 0, 0], atol=1e-12)


def test_mirror_tilt_deviates_beam_by_twice_the_tilt():
    alpha = math.radians(1.0)
    res = trace_bundle([[0, 0, -10.0]], [[0, 0, 1.0]], WL, _mirror(tilt_x=alpha))
    d = res.final_dir[0]
    deviation = math.acos(np.clip(d @ np.array([0, 0, -1.0]), -1, 1))
    assert abs(deviation - 2 * alpha) < 1e-12


def test_decenter_is_pure_translation():
    """Decentering every surface of a lens by (dx, dy) must give the same
    ray path as the centered lens fed a ray shifted by (-dx, -dy), then
    translated back -- exact invariance of the geometry."""
    centered = plano_convex_singlet(100.0, aperture_diameter_mm=20.0)
    shifted = plano_convex_singlet(100.0, aperture_diameter_mm=20.0)
    for el in shifted.elements:
        el.surface.decenter = (1.5, -0.5)
    o = np.array([[0.7, 2.0, -50.0]])
    d = np.array([[0.01, 0.0, 1.0]])
    a = trace_bundle(o, d, WL, centered)
    b = trace_bundle(o + [1.5, -0.5, 0.0], d, WL, shifted)
    assert np.allclose(b.final_point[0] - [1.5, -0.5, 0.0], a.final_point[0], atol=1e-9)
    assert np.allclose(b.final_dir, a.final_dir, atol=1e-12)
    assert abs(b.opl[0] - a.opl[0]) < 1e-9


def test_tilted_element_introduces_asymmetric_aberration():
    """Tilting a near-perfect doublet by 0.5 degrees about x raises its RMS
    wavefront error and breaks the y -> -y symmetry of the OPD map, while the
    x -> -x mirror symmetry of the tilted-about-x system is preserved (a
    symmetry the exact 3D trace must respect to numerical precision)."""
    base = compute_wavefront(achromatic_doublet(100.0), FRAUNHOFER_D_UM)
    bad = achromatic_doublet(100.0)
    for el in bad.elements:
        el.surface.tilt_x = math.radians(0.5)
    wf = compute_wavefront(bad, FRAUNHOFER_D_UM)
    assert wf.rms_waves() > 1.4 * base.rms_waves()
    opd, _, _ = wf.to_grid(64)
    opd0, _, _ = base.to_grid(64)
    assert np.max(np.abs(opd - opd[::-1, :])) > 0.1          # y-asymmetric now
    assert np.max(np.abs(opd0 - opd0[::-1, :])) < 1e-6       # untilted: symmetric
    assert np.max(np.abs(opd - opd[:, ::-1])) < 1e-6         # x symmetry preserved


def test_folded_newtonian_focus_and_chief_ray():
    t = newtonian_telescope(200.0, 5.0)
    wf = compute_wavefront(t.folded_system, WL)
    assert np.allclose(wf.image_point, t.focus_point, atol=1e-3)
    assert np.allclose(wf.chief_dir, [1, 0, 0], atol=1e-9)
    assert wf.n_total == len(wf.opd_waves)            # on-axis: nothing vignetted
    assert wf.rms_waves() < 1e-3


def test_fold_does_not_change_the_aberrations():
    """A flat mirror is path-length neutral, so the folded and unfolded
    telescopes must have the same wave aberration, field point by field point
    (the coma pattern is rotated, the RMS is not)."""
    t = newtonian_telescope(200.0, 5.0)
    for deg in (0.05, 0.1):
        th = math.radians(deg)
        a = compute_wavefront(t.system, WL, field_angle_y=th)
        b = compute_wavefront(t.folded_system, WL, field_angle_y=th)
        assert len(a.opd_waves) == len(b.opd_waves)
        assert abs(a.rms_waves() - b.rms_waves()) / a.rms_waves() < 5e-3
        assert abs(a.na_image - b.na_image) / a.na_image < 5e-3


def test_secondary_vignettes_far_off_axis():
    """The 45-degree secondary is sized for a small field; a large field must
    lose rays at it (real mechanical vignetting), not silently pass them."""
    t = newtonian_telescope(200.0, 5.0)
    wf = compute_wavefront(t.folded_system, WL, field_angle_y=math.radians(0.5))
    assert len(wf.opd_waves) < 0.9 * wf.n_total
