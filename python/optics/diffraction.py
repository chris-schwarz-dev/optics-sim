"""Fourier optics: pupil function -> point-spread function (PSF) -> MTF.

Scalar diffraction theory (Fraunhofer / single-FFT far-field form) -- see
DESIGN.md section 4 for the explicit "no vectorial diffraction, no
polarization" limitation this implies.

Pipeline: aperture + obstruction mask (supports a Newtonian's secondary
mirror and spider vanes) x exp(2j*pi*opd_waves) -> pupil function -> FFT
-> PSF -> |FFT(PSF)| -> MTF.

Pupil-to-image sampling (resolves the open item noted in DESIGN.md section
5): for an N x N pupil array at physical pixel pitch dx_pupil, zero-padded
to M x M before the FFT, the standard single-FFT Fraunhofer/Fourier-optics
sampling relation (Goodman, Introduction to Fourier Optics, ch. 5) gives
the image-plane pixel pitch:

    dx_image = (wavelength * focal_length) / (M * dx_pupil)

i.e. more padding (larger M) buys finer image-plane sampling of the same
underlying diffraction pattern -- this is what pad_factor controls below.
"""

import math

import numpy as np
from scipy.special import j1


def circular_aperture_mask(shape, radius_px: float, obstruction_ratio: float = 0.0):
    """Binary aperture mask, optionally with a central circular obstruction
    (secondary mirror), radius obstruction_ratio * radius_px."""
    ny, nx = shape
    y, x = np.indices(shape).astype(float)
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    mask = (r <= radius_px).astype(float)
    if obstruction_ratio > 0:
        mask *= (r >= obstruction_ratio * radius_px).astype(float)
    return mask


def spider_vane_mask(shape, n_vanes: int, vane_width_px: float):
    """Straight opaque vanes of given width, all passing through the exact
    center, evenly spaced by pi/n_vanes radians (n_vanes=4 gives the
    classic 2-perpendicular-line "+" cross of a typical Newtonian spider).

    Simplification: models vanes as idealized lines through the exact
    center rather than a real spider's off-center attachment geometry --
    enough to produce the characteristic diffraction spikes, not a
    mechanically accurate spider model.
    """
    ny, nx = shape
    y, x = np.indices(shape).astype(float)
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    dy, dx = y - cy, x - cx
    mask = np.ones(shape)
    for i in range(n_vanes):
        theta = i * math.pi / n_vanes
        dist = np.abs(dx * math.sin(theta) - dy * math.cos(theta))
        mask *= (dist >= vane_width_px / 2.0).astype(float)
    return mask


def pupil_function(aperture_mask, opd_waves):
    """Complex pupil function P = aperture_mask * exp(2j*pi*opd_waves)."""
    return aperture_mask * np.exp(2j * np.pi * opd_waves)


def image_plane_pixel_scale(dx_pupil_mm: float, wavelength_um: float,
                             focal_length_mm: float, padded_size: int) -> float:
    """Image-plane pixel pitch (mm) for a padded_size x padded_size FFT of
    a pupil sampled at dx_pupil_mm -- see module docstring for the
    formula's derivation/reference."""
    wavelength_mm = wavelength_um * 1e-3
    return (wavelength_mm * focal_length_mm) / (padded_size * dx_pupil_mm)


def psf_from_pupil(pupil, pad_factor: int = 4):
    """Point-spread function via FFT of the zero-padded pupil function.
    Returns the PSF array, normalized to unit total energy (sum = 1) --
    the standard convention for comparing energy distribution between
    obstructed/unobstructed apertures."""
    ny, nx = pupil.shape
    py, px = ny * pad_factor, nx * pad_factor
    padded = np.zeros((py, px), dtype=complex)
    oy, ox = (py - ny) // 2, (px - nx) // 2
    padded[oy:oy + ny, ox:ox + nx] = pupil
    field = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(padded)))
    psf = np.abs(field) ** 2
    psf /= psf.sum()
    return psf


def mtf_from_psf(psf):
    """Modulation transfer function: normalized magnitude of FFT(PSF)."""
    otf = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(psf)))
    mtf = np.abs(otf)
    mtf /= mtf.max()
    return mtf


def airy_pattern_reference(radii_mm, wavelength_um: float, aperture_radius_mm: float,
                            focal_length_mm: float):
    """Closed-form Airy pattern intensity at the given image-plane radii
    (mm from the center), for validation (DESIGN.md section 8):

        I(theta) = I0 * [2*J1(x)/x]^2,  x = k*a*sin(theta)

    with k=2*pi/wavelength, a=aperture_radius_mm, and sin(theta) ~=
    radius_mm/focal_length_mm (small-angle image-plane geometry -- valid
    here since this is the reference to check the FFT pipeline against,
    not a claim about ray angles inside the optical system). Normalized
    so I(0) = 1 (peak), matching how the FFT-based PSF is typically
    renormalized for shape comparison (not the psf_from_pupil energy
    normalization, which sums to 1 instead -- callers compare shapes, not
    raw amplitudes, across the two).
    """
    wavelength_mm = wavelength_um * 1e-3
    k = 2 * math.pi / wavelength_mm
    radii_mm = np.asarray(radii_mm, dtype=float)
    sin_theta = radii_mm / focal_length_mm
    x = k * aperture_radius_mm * sin_theta
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = np.where(np.abs(x) < 1e-9, 1.0, 2.0 * j1(x) / x)
    return amp ** 2


def first_airy_dark_ring_radius_mm(wavelength_um: float, aperture_radius_mm: float,
                                    focal_length_mm: float) -> float:
    """Radius of the first dark ring: sin(theta) = 1.22*wavelength/D (D =
    2*aperture_radius_mm), the Rayleigh-criterion radius, in image-plane mm."""
    wavelength_mm = wavelength_um * 1e-3
    diameter_mm = 2.0 * aperture_radius_mm
    sin_theta = 1.22 * wavelength_mm / diameter_mm
    return sin_theta * focal_length_mm


def radial_profile(image, center=None):
    """Azimuthally-averaged radial profile of a 2D array: returns
    (radii_px, mean_value_at_radius), radii in pixels from center."""
    ny, nx = image.shape
    if center is None:
        center = ((ny - 1) / 2.0, (nx - 1) / 2.0)
    y, x = np.indices(image.shape).astype(float)
    r = np.sqrt((y - center[0]) ** 2 + (x - center[1]) ** 2)
    r_int = r.astype(int)
    max_r = r_int.max()
    sums = np.bincount(r_int.ravel(), weights=image.ravel(), minlength=max_r + 1)
    counts = np.bincount(r_int.ravel(), minlength=max_r + 1)
    profile = sums / np.maximum(counts, 1)
    return np.arange(max_r + 1), profile


# --- wavefront -> PSF/MTF with correct physical scaling -------------------

def image_pitch_mm(wf, n: int, pad_factor: int, wavelength_um: float = None) -> float:
    """Image-plane pixel pitch (mm, in the plane through the image point
    perpendicular to the chief ray) of psf_from_wavefront's output:

        dx = lambda * R / (M * dxi),   M = n * pad_factor, dxi = 2*rho / n

    with R the reference-sphere radius and rho the traced exit-pupil radius
    (wavefront.Wavefront). Only the ratio rho/R (the image-space NA)
    matters physically, so this is independent of where the sphere sits."""
    wl_mm = (wavelength_um or wf.wavelength_um) * 1e-3
    return wl_mm * wf.ref_radius * n / (2.0 * wf.pupil_radius_mm * n * pad_factor)


def psf_from_wavefront(wf, n: int = 256, pad_factor: int = 4, obstruction_ratio: float = 0.0,
                       n_vanes: int = 0, vane_width_fraction: float = 0.0, extra_mask=None):
    """PSF of a traced wavefront (wavefront.compute_wavefront). Resamples the
    OPD onto an n x n exit-pupil grid, applies an optional central
    obstruction (fraction of the pupil radius), spider vanes (`n_vanes`
    lines through the center, width = vane_width_fraction * pupil radius)
    and any extra mask, then FFTs. Returns (psf, pitch_mm); the PSF array
    axes are (e2, e1) of the wavefront, i.e. psf[iy, ix] at image-plane offset
    ((ix - M/2) * pitch) e1 + ((iy - M/2) * pitch) e2 from the image point."""
    opd, mask, _ = wf.to_grid(n)
    if obstruction_ratio > 0:
        mask = mask * circular_aperture_mask((n, n), radius_px=n / 2, obstruction_ratio=obstruction_ratio)
    if n_vanes:
        mask = mask * spider_vane_mask((n, n), n_vanes=n_vanes, vane_width_px=vane_width_fraction * n / 2)
    if extra_mask is not None:
        mask = mask * extra_mask
    psf = psf_from_pupil(pupil_function(mask, opd), pad_factor=pad_factor)
    return psf, image_pitch_mm(wf, n, pad_factor)


def psf_centroid(psf, pitch_mm: float):
    """Intensity-weighted centroid (mm) of a PSF relative to the array's
    center pixel (M/2, M/2), i.e. relative to the reference image point:
    returns (cx, cy) along the array's (axis 1, axis 0) directions."""
    m_y, m_x = psf.shape
    y, x = np.indices(psf.shape).astype(float)
    total = psf.sum()
    return ((psf * (x - m_x // 2)).sum() / total * pitch_mm,
            (psf * (y - m_y // 2)).sum() / total * pitch_mm)


def mtf_frequencies(pitch_mm: float, size: int):
    """Spatial-frequency axis (cycles/mm) of mtf_from_psf's output, which is
    fftshift-ed so index size//2 is zero frequency."""
    return (np.arange(size) - size // 2) / (size * pitch_mm)


def diffraction_limited_mtf(nu, wavelength_um: float, na: float):
    """Closed-form MTF of an unobstructed circular aperture (Goodman ch. 6;
    Born & Wolf): MTF(s) = (2/pi) * (acos(s) - s*sqrt(1 - s^2)), s = nu/nu_c,
    cutoff nu_c = 2*NA/lambda (= 1/(lambda * F#) in air, for the usual
    working F-number F# = 1/(2 NA)). nu in cycles/mm."""
    nu_c = 2.0 * na / (wavelength_um * 1e-3)
    s = np.clip(np.abs(np.asarray(nu, dtype=float)) / nu_c, 0.0, 1.0)
    return (2.0 / np.pi) * (np.arccos(s) - s * np.sqrt(1.0 - s * s))


def mtf_axis_slices(psf, pitch_mm: float):
    """MTF along the two image axes through zero frequency: returns
    (nu_cyc_per_mm, mtf_along_e1, mtf_along_e2) for nu >= 0. For an
    off-axis field these are the two orthogonal (e.g. tangential/sagittal)
    contrast curves."""
    mtf = mtf_from_psf(psf)
    m_y, m_x = mtf.shape
    nu_x = mtf_frequencies(pitch_mm, m_x)[m_x // 2:]
    return nu_x, mtf[m_y // 2, m_x // 2:], mtf[m_y // 2:, m_x // 2]
