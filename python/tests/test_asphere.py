"""EvenAsphereSurface: sag/gradient against the closed form, intersection
against independent constructions (exact conic quadratic; the XY-polynomial
PolynomialSurface with the same r^4/r^6 terms expanded)."""

import numpy as np
import pytest

from optics.surfaces import EvenAsphereSurface, ConicSurface, PolynomialSurface


def test_sag_matches_closed_form():
    s = EvenAsphereSurface(vertex_z=0.0, semi_diameter=10.0, radius=25.0, conic_constant=-0.7,
                           coefficients={4: 2e-5, 6: -3e-8, 8: 1e-11})
    r = np.linspace(0, 9, 7)
    c, k = 1 / 25.0, -0.7
    expect = c * r**2 / (1 + np.sqrt(1 - (1 + k) * c * c * r**2)) + 2e-5 * r**4 - 3e-8 * r**6 + 1e-11 * r**8
    assert np.allclose(s.sag(r, 0 * r), expect, rtol=0, atol=1e-13)


def test_gradient_matches_finite_difference():
    s = EvenAsphereSurface(vertex_z=0.0, semi_diameter=10.0, radius=-18.0, conic_constant=1.3,
                           coefficients={4: -4e-5, 6: 6e-8, 10: 2e-14})
    x, y = np.array([0.3, 4.0, -6.5]), np.array([1.0, -2.5, 3.0])
    h = 1e-6
    gx, gy = s.sag_gradient(x, y)
    assert np.allclose(gx, (s.sag(x + h, y) - s.sag(x - h, y)) / (2 * h), atol=1e-8)
    assert np.allclose(gy, (s.sag(x, y + h) - s.sag(x, y - h)) / (2 * h), atol=1e-8)


def _rays(n=200, seed=1):
    rng = np.random.default_rng(seed)
    o = np.column_stack([rng.uniform(-6, 6, n), rng.uniform(-6, 6, n), np.full(n, -20.0)])
    d = np.column_stack([rng.uniform(-0.2, 0.2, n), rng.uniform(-0.2, 0.2, n), np.ones(n)])
    return o, d / np.linalg.norm(d, axis=1, keepdims=True)


def test_no_polynomial_reduces_to_conic():
    o, d = _rays()
    a = EvenAsphereSurface(vertex_z=2.0, semi_diameter=9.0, radius=-15.0, conic_constant=-2.0)
    b = ConicSurface(vertex_z=2.0, semi_diameter=9.0, radius=-15.0, conic_constant=-2.0)
    ta, _, _ = a.intersect(o, d)
    tb, _, _ = b.intersect(o, d)
    assert np.allclose(ta, tb, equal_nan=True)


@pytest.mark.parametrize("radius", [12.0, -30.0])
def test_intersection_matches_xy_polynomial(radius):
    a4, a6 = 3e-5, -2e-7
    asph = EvenAsphereSurface(vertex_z=1.0, semi_diameter=9.0, radius=radius, conic_constant=-0.5,
                              coefficients={4: a4, 6: a6})
    # r^4 = x^4 + 2x^2y^2 + y^4 ; r^6 = x^6 + 3x^4y^2 + 3x^2y^4 + y^6
    poly = PolynomialSurface(vertex_z=1.0, semi_diameter=9.0, radius=radius, conic_constant=-0.5,
                             coefficients={(4, 0): a4, (2, 2): 2 * a4, (0, 4): a4,
                                           (6, 0): a6, (4, 2): 3 * a6, (2, 4): 3 * a6, (0, 6): a6})
    o, d = _rays()
    ta, pa, na = asph.intersect(o, d)
    tp, pp, npl = poly.intersect(o, d)
    ok = np.isfinite(ta) & np.isfinite(tp)
    assert ok.sum() > 150
    assert np.array_equal(np.isfinite(ta), np.isfinite(tp))
    assert np.allclose(pa[ok], pp[ok], atol=1e-9)
    assert np.allclose(np.abs(np.sum(na[ok] * npl[ok], axis=1)), 1.0, atol=1e-10)
    loc = pa[ok] - [0, 0, 1.0]
    assert np.allclose(loc[:, 2], asph.sag(loc[:, 0], loc[:, 1]), atol=1e-10)


def test_far_ray_hits_vertex_sheet_of_concave_sphere():
    """Regression: a ray starting more than 2|R| in front of a surface that is
    concave toward it must hit the sheet through the vertex, not the far side
    of the sphere (found when zoom gaps exceeded 2|R| with wide apertures)."""
    s = ConicSurface(vertex_z=0.0, semi_diameter=1e3, radius=-15.0, conic_constant=0.0)
    o = np.array([[0.0, 3.0, -100.0]])
    d = np.array([[0.0, 0.0, 1.0]])
    t, p, _ = s.intersect(o, d)
    expect_z = -(15.0 - np.sqrt(15.0 ** 2 - 9.0))      # sag of the near sheet at y = 3
    assert np.isclose(p[0, 2], expect_z, atol=1e-12)
    a = EvenAsphereSurface(vertex_z=0.0, semi_diameter=1e3, radius=-15.0, coefficients={4: 1e-6})
    t, p, _ = a.intersect(o, d)
    assert np.isclose(p[0, 2], expect_z + 1e-6 * 81, atol=1e-10)
