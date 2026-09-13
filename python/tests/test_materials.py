"""Validation: Sellmeier dispersion against known physical direction (not
precise external numbers -- those are pulled from refractiveindex.info at
data-entry time and are checked here only for internal consistency)."""

from optics.materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM, load_glass_catalog


def test_nbk7_index_near_expected_d_line_value():
    """N-BK7's published nd is 1.5168 (refractiveindex.info SCHOTT catalog);
    the Sellmeier formula should reproduce it closely at the d-line."""
    catalog = load_glass_catalog()
    n_d = catalog["N-BK7"].index_at(FRAUNHOFER_D_UM)
    assert abs(n_d - 1.5168) < 1e-3


def test_normal_dispersion_blue_index_exceeds_red():
    """Normal dispersion (every standard crown/flint glass in the visible):
    refractive index decreases with increasing wavelength, i.e. n(F, blue)
    > n(C, red). This is what makes a positive lens focus blue light
    closer than red (tested in test_raytrace.py)."""
    catalog = load_glass_catalog()
    glass = catalog["N-BK7"]
    assert glass.index_at(FRAUNHOFER_F_UM) > glass.index_at(FRAUNHOFER_C_UM)
