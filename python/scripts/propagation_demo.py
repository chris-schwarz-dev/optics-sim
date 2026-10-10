#!/usr/bin/env python3
"""Demo: scalar wave propagation. Top row: a 0.5 mm circular aperture
illuminated by a plane wave, from the near field (Fresnel number ~ 10) to the
far field (~ 0.1) -- the Poisson-type central spot and zone rings turn into an
Airy pattern. Bottom row: through-focus PSF of an f/5 singlet, where
spherical aberration makes the pattern asymmetric about best focus.

Usage: python propagation_demo.py [output_dir]  (default: ../../assets)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optics.propagation import angular_spectrum, fresnel_number, intensity, psf_at_defocus
from optics.systems import plano_convex_singlet
from optics.wavefront import compute_wavefront

WL = 0.55


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "assets")
    os.makedirs(out_dir, exist_ok=True)

    n, pitch, a = 1024, 0.004, 0.25
    c = (np.arange(n) - n / 2) * pitch
    x, y = np.meshgrid(c, c)
    aperture = ((x ** 2 + y ** 2) <= a ** 2).astype(complex)

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    for ax, z in zip(axes[0], (10.0, 40.0, 140.0, 800.0)):
        field = angular_spectrum(aperture, pitch, WL, z)
        half = int(0.6 / pitch) if z < 500 else int(1.2 / pitch)
        crop = intensity(field)[n // 2 - half:n // 2 + half, n // 2 - half:n // 2 + half]
        ext = half * pitch
        ax.imshow(crop, cmap="inferno", extent=[-ext, ext, -ext, ext])
        ax.set_title(f"z = {z:g} mm, N_F = {fresnel_number(a, z, WL):.2f}", fontsize=9)
        ax.set_xlabel("mm")

    system = plano_convex_singlet(100.0, aperture_diameter_mm=10.0)   # f/10 singlet: mild SA
    wf = compute_wavefront(system, WL)
    for ax, d in zip(axes[1], (-0.5, 0.0, 0.5, 1.0)):
        psf, pitch_img = psf_at_defocus(wf, d, n=192, pad_factor=4)
        half = int(0.05 / pitch_img)
        crop = psf[psf.shape[0] // 2 - half:psf.shape[0] // 2 + half, psf.shape[1] // 2 - half:psf.shape[1] // 2 + half]
        ext = half * pitch_img * 1e3
        ax.imshow(np.log10(crop / psf.max() + 1e-4), cmap="inferno", vmin=-3, vmax=0, extent=[-ext, ext, -ext, ext])
        ax.set_title(f"singlet f/10, defocus {d:+.1f} mm", fontsize=9)
        ax.set_xlabel("um")

    fig.suptitle("Angular-spectrum propagation: Fresnel to Fraunhofer (top), through-focus PSF (bottom)")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "propagation_demo.png")
    fig.savefig(out_path, dpi=130)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
