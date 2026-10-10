"""Independent cross-check against `rayoptics` (Michael Hayford's sequential
ray-tracing package) -- DESIGN.md section 8's "known singlet lens spherical
aberration" target, done against another tracer on the identical prescription
rather than an internally-invented number.

Two layers:
* PINNED reference values (recorded from rayoptics 0.9.8 on 2026-10-10, same
  glass data, same radii/thicknesses) -- always run, no extra dependency.
* A LIVE cross-check that rebuilds the prescription in rayoptics and
  compares again -- skipped when rayoptics is not installed
  (`pip install rayoptics`; only its non-GUI modules are imported).

Compared quantity: where a collimated ray at height h crosses the optical axis
(longitudinal ray position), plus paraxial focal length / back focal
distance. Agreement is ~1e-6 mm; the tolerance below is 1e-4 mm.
"""

import pytest

from optics.materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM
from optics.raytrace import axis_crossing_z, effective_focal_length, trace_heights
from optics.systems import achromatic_doublet, plano_convex_singlet

TOL_MM = 1e-4

# plano-convex N-BK7, f = 100 mm, 20 mm aperture, 3 mm thick, 587.6 nm.
# rayoptics: EFL 100.00000000, BFL 98.02214986 (from the rear plane at z = 3)
SINGLET_REF = {  # height mm -> axis crossing z (mm)
    0.01: 101.02214977,
    2.5: 100.95392900,
    5.0: 100.74869494,
    7.5: 100.40471845,
    9.9: 99.94122884,
}

# achromatic doublet N-BK7 + N-F2, f = 100 mm design, 10 mm aperture
DOUBLET_REF = {  # (wavelength nm, height mm) -> axis crossing z (mm)
    (486.1, 0.01): 100.99419537,
    (486.1, 4.9): 100.92583620,
    (587.6, 0.01): 100.97275217,
    (587.6, 4.9): 100.88509932,
    (656.3, 0.01): 101.03445003,
    (656.3, 4.9): 100.93926702,
}


def _crossing(system, wl_um, h):
    r = trace_heights(system, 0.0, [wl_um], [h])[wl_um][0]
    assert not r.vignetted
    return axis_crossing_z(r.path[-1], r.final_direction)


def test_singlet_matches_pinned_rayoptics_values():
    system = plano_convex_singlet(100.0, aperture_diameter_mm=20.0, center_thickness_mm=3.0)
    for h, z_ref in SINGLET_REF.items():
        assert abs(_crossing(system, FRAUNHOFER_D_UM, h) - z_ref) < TOL_MM, h
    # longitudinal spherical aberration, marginal (9.9) vs paraxial (0.01) ray
    lsa = _crossing(system, FRAUNHOFER_D_UM, 0.01) - _crossing(system, FRAUNHOFER_D_UM, 9.9)
    assert abs(lsa - (101.02214977 - 99.94122884)) < TOL_MM


def test_doublet_matches_pinned_rayoptics_values():
    system = achromatic_doublet(100.0)
    for (wl_nm, h), z_ref in DOUBLET_REF.items():
        assert abs(_crossing(system, wl_nm / 1000.0, h) - z_ref) < TOL_MM, (wl_nm, h)


def test_singlet_live_rayoptics_crosscheck():
    pytest.importorskip("rayoptics.optical.opticalmodel")
    from rayoptics.optical.opticalmodel import OpticalModel
    from rayoptics.raytr import trace
    from rayoptics.raytr.opticalspec import FieldSpec, PupilSpec, WvlSpec

    system = plano_convex_singlet(100.0, aperture_diameter_mm=20.0, center_thickness_mm=3.0)
    opm = OpticalModel()
    sm, osp = opm["seq_model"], opm["optical_spec"]
    osp["pupil"] = PupilSpec(osp, key=["object", "pupil"], value=20.0)
    osp["fov"] = FieldSpec(osp, key=["object", "angle"], value=0.0, flds=[0.0])
    osp["wvls"] = WvlSpec([(587.6, 1.0)], ref_wl=0)
    opm.radius_mode = True
    sm.gaps[0].thi = 1e10
    sm.add_surface([system.elements[0].surface.radius, 3.0, "N-BK7", "Schott"])
    sm.set_stop()
    sm.add_surface([0.0, 95.0])
    opm.update_model()

    fod = opm["parax_model"].opt_model["analysis_results"]["parax_data"].fod
    assert abs(fod.efl - effective_focal_length(system)) < 1e-3
    fld = osp.field_of_view.fields[0]
    for h in (2.5, 5.0, 9.9):
        ray = trace.trace_base(opm, [0.0, h / 10.0], fld, 587.6)[0]
        p, d = ray[2][0], ray[2][1]
        z_ref = 3.0 + (-p[1] / d[1]) * d[2]
        assert abs(_crossing(system, FRAUNHOFER_D_UM, h) - z_ref) < TOL_MM
