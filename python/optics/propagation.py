"""Scalar wave propagation: near field, far field and through-focus.

`diffraction.py` computes the field at the focus (a Fraunhofer transform of
the exit pupil). This module adds the missing pieces:

* `angular_spectrum` -- exact scalar free-space propagation of a sampled
  complex field over any distance z (no paraxial/Fresnel approximation),
  with the Matsushima-Shimobaba band limit that suppresses the aliasing
  the plain transfer function produces at large z. Fresnel and Fraunhofer
  diffraction are its limits, so one routine covers aperture/edge/dust
  diffraction at small Fresnel number, Talbot self-imaging, beam
  propagation, and so on:

      U(x, y, z) = IFFT[ FFT(U0) * exp(i * 2*pi * z * sqrt(1/lambda^2 - fx^2 - fy^2)) ]

  Evanescent components (fx^2 + fy^2 > 1/lambda^2) decay as
  exp(-2*pi*|z|*sqrt(fx^2 + fy^2 - 1/lambda^2)).

* `psf_at_defocus` / `through_focus_psf` -- the image-space field at a plane
  displaced by delta along the chief ray from the traced focus. Uses the exact
  spherical-wave path change |S - Q'| ~= R + delta*cos(alpha) per ray (cos(alpha)
  the ray's direction cosine to the chief ray, from the exit-pupil coordinates)
  instead of the usual paraxial quadratic defocus term -- Debye-style
  scalar through-focus, valid while delta << R and the image-plane
  coordinates << R.

Units: millimeters; wavelength in micrometers (as elsewhere); fields are
complex arrays, axis 0 = y, axis 1 = x, uniform pitch `pitch_mm` in both.
Scalar theory only (no polarization / vectorial high-NA effects).
"""

import numpy as np

from .diffraction import psf_from_pupil, pupil_function


def fresnel_number(aperture_radius_mm: float, z_mm: float, wavelength_um: float) -> float:
    """N_F = a^2 / (lambda * z). N_F >> 1: near field (geometric shadow plus
    ripples); N_F << 1: far field (Fraunhofer)."""
    return aperture_radius_mm ** 2 / (wavelength_um * 1e-3 * z_mm)


def angular_spectrum(field, pitch_mm: float, wavelength_um: float, z_mm: float,
                     band_limit: bool = True, pad_factor: int = 2):
    """Propagate `field` (2D complex array) a distance z (mm; negative
    back-propagates) in a homogeneous medium of index 1.

    pad_factor: the field is zero-padded to pad_factor times its size before
    the FFT so the periodic boundary of the FFT does not wrap diffracted light
    back into the window (the result is cropped back). Light that spreads
    beyond (pad_factor - 1)/2 field widths still wraps -- choose the window
    and z accordingly (the Fresnel scale is sqrt(lambda * z)).
    band_limit: apply the Matsushima-Shimobaba limit
    |f| < 1 / (lambda * sqrt((2 * df * z)^2 + 1)), df = 1/(padded width), which
    removes the spatial frequencies whose transfer-function phase is
    undersampled (the source of ASM aliasing at large z)."""
    u0 = np.asarray(field, dtype=complex)
    ny, nx = u0.shape
    py, px = ny * pad_factor, nx * pad_factor
    padded = np.zeros((py, px), dtype=complex)
    oy, ox = (py - ny) // 2, (px - nx) // 2
    padded[oy:oy + ny, ox:ox + nx] = u0

    lam = wavelength_um * 1e-3
    fx = np.fft.fftfreq(px, d=pitch_mm)[None, :]
    fy = np.fft.fftfreq(py, d=pitch_mm)[:, None]
    arg = 1.0 / lam ** 2 - fx ** 2 - fy ** 2
    propagating = arg > 0
    root = np.sqrt(np.abs(arg))
    h = np.where(propagating, np.exp(2j * np.pi * z_mm * root), np.exp(-2 * np.pi * abs(z_mm) * root))

    if band_limit and z_mm != 0:
        limit_x = 1.0 / (lam * np.sqrt((2.0 / (px * pitch_mm) * abs(z_mm)) ** 2 + 1.0))
        limit_y = 1.0 / (lam * np.sqrt((2.0 / (py * pitch_mm) * abs(z_mm)) ** 2 + 1.0))
        h = h * ((np.abs(fx) <= limit_x) & (np.abs(fy) <= limit_y))

    out = np.fft.ifft2(np.fft.fft2(padded) * h)
    return out[oy:oy + ny, ox:ox + nx]


def intensity(field):
    return np.abs(field) ** 2


def second_moment_radius(intensity_map, pitch_mm: float) -> float:
    """1/e^2 beam radius w = sqrt(2 <r^2>) from the intensity's
    second moment (equals the Gaussian 1/e^2 radius for a Gaussian beam)."""
    ny, nx = intensity_map.shape
    y, x = np.indices(intensity_map.shape).astype(float)
    total = intensity_map.sum()
    cx = (intensity_map * x).sum() / total
    cy = (intensity_map * y).sum() / total
    r2 = (intensity_map * ((x - cx) ** 2 + (y - cy) ** 2)).sum() / total
    return float(np.sqrt(2.0 * r2) * pitch_mm)


def psf_at_defocus(wf, delta_mm: float, n: int = 256, pad_factor: int = 4, **mask_kwargs):
    """PSF in the plane displaced by `delta_mm` along the chief ray from the
    traced image point (positive = further along the propagation direction,
    i.e. beyond focus). Extra OPD per ray: delta * cos(alpha) / lambda with
    cos(alpha) = sqrt(1 - rho^2 / R^2) -- exact spherical-wave path change, see
    module docstring. mask_kwargs: obstruction_ratio, n_vanes,
    vane_width_fraction (as in diffraction.psf_from_wavefront).

    Returns (psf, pitch_mm); the pitch is the in-focus pitch (the transverse
    sampling relation lambda*R/(M*dxi) is unchanged to first order)."""
    from .diffraction import circular_aperture_mask, image_pitch_mm, spider_vane_mask

    opd, mask, rho = wf.to_grid(n)
    pitch = 2.0 * rho / n
    c = (np.arange(n) - (n - 1) / 2.0) * pitch
    gx, gy = np.meshgrid(c, c)
    cos_alpha = np.sqrt(np.maximum(1.0 - (gx ** 2 + gy ** 2) / wf.ref_radius ** 2, 0.0))
    opd = opd + delta_mm * cos_alpha / (wf.wavelength_um * 1e-3)

    obstruction = mask_kwargs.get("obstruction_ratio", 0.0)
    if obstruction > 0:
        mask = mask * circular_aperture_mask((n, n), radius_px=n / 2, obstruction_ratio=obstruction)
    if mask_kwargs.get("n_vanes"):
        mask = mask * spider_vane_mask((n, n), n_vanes=mask_kwargs["n_vanes"],
                                       vane_width_px=mask_kwargs.get("vane_width_fraction", 0.0) * n / 2)
    psf = psf_from_pupil(pupil_function(mask, np.where(mask > 0, opd, 0.0)), pad_factor=pad_factor)
    return psf, image_pitch_mm(wf, n, pad_factor)


def through_focus_psf(wf, deltas_mm, **kwargs):
    """List of (delta_mm, psf, pitch_mm) for each defocus in deltas_mm."""
    return [(d, *psf_at_defocus(wf, d, **kwargs)) for d in deltas_mm]


def axial_intensity(wf, deltas_mm, n: int = 128, pad_factor: int = 4):
    """On-axis (peak-pixel-at-center) intensity vs. defocus, normalized so a
    perfect pupil at focus is 1 (uses the focal-plane value of the same
    pupil as reference). Returns an array matching deltas_mm."""
    vals = []
    for d in deltas_mm:
        psf, _ = psf_at_defocus(wf, d, n=n, pad_factor=pad_factor)
        m = psf.shape[0] // 2
        vals.append(psf[m, m])
    return np.array(vals) / psf_at_defocus(wf, 0.0, n=n, pad_factor=pad_factor)[0][
        psf.shape[0] // 2, psf.shape[0] // 2]
