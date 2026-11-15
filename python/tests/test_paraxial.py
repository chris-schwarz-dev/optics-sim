"""ynu paraxial engine: against the thick-lens closed form, Newton's
imaging equation, exact near-axis real rays, and the entrance pupil against
a direct construction (the stop imaged backwards through the front group).
Also ModelGlass against SCHOTT Sellmeier data."""

import math

import numpy as np
import pytest

from optics.imaging.paraxial import ParaxialSystem, first_order, image_distance
from optics.materials import ModelGlass, load_glass_catalog, normal_line_pgf
from optics.raytrace import OpticalSystem, SurfaceElement, effective_focal_length
from optics.surfaces import SphericalSurface, PlaneSurface
from optics.wavefront import paraxial_focus_z


def test_thick_lens_closed_form():
    n, r1, r2, d = 1.6, 40.0, -60.0, 6.0
    ps = ParaxialSystem(c=[1 / r1, 1 / r2], t=[d, 50.0], n=[n, 1.0])
    fo = first_order(ps, 5.0)
    phi = (n - 1) * (1 / r1 - 1 / r2 + (n - 1) * d / (n * r1 * r2))
    assert math.isclose(fo.efl, 1 / phi, rel_tol=1e-12)
    assert math.isclose(fo.bfl, (1 / phi) * (1 - (n - 1) * d / (n * r1)), rel_tol=1e-12)
    s = 300.0
    fo2 = first_order(ps, 5.0, s)
    x = -(s - fo.ffl)                       # object relative to F (negative: in front)
    xp = fo2.image_distance - fo.bfl        # image relative to F'
    assert math.isclose(x * xp, -fo.efl ** 2, rel_tol=1e-9)       # Newton: x x' = -f^2
    assert math.isclose(fo2.magnification, fo.efl / x, rel_tol=1e-9)


def _triplet():
    g1, g2 = ModelGlass(1.62, 60.3), ModelGlass(1.62, 36.4)
    rows = [(21.48, 2.0, g1), (-124.1, 5.0, None), (-19.1, 1.0, g2), (22.0, 2.0, None),
            (math.inf, 2.0, None), (328.9, 2.2, g1), (-16.7, 40.0, None)]
    return rows, 4


def _paraxial(rows, stop, wl=0.5876):
    return ParaxialSystem(c=[0 if math.isinf(r) else 1 / r for r, _, _ in rows], t=[t for _, t, _ in rows],
                          n=[g.index_at(wl) if g else 1.0 for _, _, g in rows], stop=stop)


def test_triplet_against_real_rays():
    rows, stop = _triplet()
    wl = 0.5876
    fo = first_order(_paraxial(rows, stop, wl), 3.0)
    els, z = [], 0.0
    for i, (r, t, g) in enumerate(rows):
        s = PlaneSurface(vertex_z=z, semi_diameter=6.0) if math.isinf(r) else \
            SphericalSurface(vertex_z=z, semi_diameter=6.0, radius=r)
        els.append(SurfaceElement(surface=s, material_after=g or 1.0, passthrough=(i == stop)))
        z += t
    sysr = OpticalSystem(elements=els, stop_index=stop)
    assert math.isclose(fo.efl, effective_focal_length(sysr, wl, height=1e-4), rel_tol=1e-6)
    z_last = sum(t for _, t, _ in rows[:-1])
    assert math.isclose(z_last + fo.bfl, paraxial_focus_z(sysr, wavelength_um=wl, height=1e-5), abs_tol=1e-5)


def test_entrance_pupil_is_image_of_stop():
    rows, stop = _triplet()
    fo = first_order(_paraxial(rows, stop), 3.0)
    front = rows[:stop]
    n_after = [g.index_at(0.5876) if g else 1.0 for _, _, g in front]
    n_before = [1.0] + n_after[:-1]
    # reversed front group: order reversed, curvatures negated, indices swapped
    c_rev = [-(0 if math.isinf(r) else 1 / r) for r, _, _ in front][::-1]
    t_rev = [t for _, t, _ in front][::-1]          # t_rev[0]: last front surface -> stop
    ps_rev = ParaxialSystem(c=c_rev, t=t_rev[1:] + [0.0], n=n_before[::-1], n0=1.0)
    img = image_distance(ps_rev, t_rev[0])          # measured from the first surface, backwards
    assert math.isclose(fo.entrance_pupil_z, -img, rel_tol=1e-9)
    assert math.isclose(fo.f_number, fo.working_f_number, rel_tol=1e-9)


@pytest.mark.parametrize("name,tol", [("N-BK7", 5e-6), ("F2", 1e-5), ("N-F2", 5e-5), ("N-SF5", 8e-5)])
def test_model_glass_reproduces_sellmeier(name, tol):
    g = load_glass_catalog()[name]
    nd, nf, nc, ng = (g.index_at(w) for w in (0.5875618, 0.4861327, 0.6562725, 0.4358343))
    vd = (nd - 1) / (nf - nc)
    pgf = (ng - nf) / (nf - nc)
    m = ModelGlass(nd, vd, pgf)
    assert math.isclose(m.index_at(0.5875618), nd, abs_tol=1e-12)
    for w in np.linspace(0.436, 0.656, 23):
        assert abs(m.index_at(w) - g.index_at(w)) < tol
    if name == "N-BK7":
        assert abs(pgf - normal_line_pgf(vd)) < 3e-3     # BK7 is a "normal" glass
