"""Fourier optics: pupil function -> point-spread function (PSF) -> MTF.

Scalar diffraction theory (Fraunhofer / single-FFT far-field form) — see
DESIGN.md section 4 for the explicit "no vectorial diffraction, no
polarization" limitation this implies.

Pipeline: aperture + obstruction mask (supports a Newtonian's secondary
mirror and spider vanes) x exp(i*k*OPD) -> pupil function -> FFT -> PSF
-> |FFT(PSF)| -> MTF. Sampling (pixel scale, zero-padding factor) must
satisfy the Fourier-optics sampling theorem for the given
wavelength/aperture/focal-length combination (Goodman, Introduction to
Fourier Optics, ch. 5) -- see DESIGN.md section 5, not fixed yet.
"""


def circular_aperture_mask(shape, radius_px: float, obstruction_ratio: float = 0.0):
    """Binary (or antialiased) aperture mask, optionally with a central
    circular obstruction (secondary mirror)."""
    raise NotImplementedError


def spider_vane_mask(shape, n_vanes: int, vane_width_px: float):
    """Mask for spider-vane supports (produces the classic diffraction
    spikes when combined with circular_aperture_mask)."""
    raise NotImplementedError


def pupil_function(aperture_mask, opd_waves) -> "numpy.ndarray":
    """Complex pupil function P = aperture_mask * exp(2j*pi*opd_waves)."""
    raise NotImplementedError


def psf_from_pupil(pupil, pad_factor: int = 4) -> "numpy.ndarray":
    """Point-spread function via FFT of the (zero-padded) pupil function."""
    raise NotImplementedError


def mtf_from_psf(psf) -> "numpy.ndarray":
    """Modulation transfer function: normalized magnitude of FFT(PSF)."""
    raise NotImplementedError


def airy_pattern_reference(shape, wavelength_um: float, aperture_radius_mm: float,
                            focal_length_mm: float):
    """Closed-form Airy pattern for validation (DESIGN.md section 8) --
    intensity I(theta) = I0 * [2*J1(x)/x]^2, x = k*a*sin(theta). Computed
    independently of the FFT pipeline so it can serve as ground truth."""
    raise NotImplementedError
