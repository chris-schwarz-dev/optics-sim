#!/usr/bin/env python3
"""Demo: full pipeline for the plano-convex singlet -- ray trace -> OPD
(wavefront.py) -> pupil function -> PSF (diffraction.py) -- compared
side-by-side against the diffraction-limited (zero-OPD) Airy case, so the
effect of the singlet's spherical aberration on the actual image is
visible, not just implied by the ray-trace numbers in test_raytrace.py.

Usage: python3 psf_demo.py [output_dir]  (default: ../../assets)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optics.diffraction import (
    circular_aperture_mask,
    psf_from_pupil,
    pupil_function,
)
from optics.materials import FRAUNHOFER_D_UM
from optics.systems import plano_convex_singlet
from optics.wavefront import opd_map_from_radial_profile, opd_radial_profile

FOCAL_LENGTH_MM = 100.0
N_PUPIL = 256
PAD_FACTOR = 8
CROP = 64  # pixels around center to display


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "assets")
    os.makedirs(out_dir, exist_ok=True)

    system = plano_convex_singlet(focal_length_mm=FOCAL_LENGTH_MM)
    aperture_radius_mm = system.elements[0].surface.semi_diameter

    heights_mm, opd_waves = opd_radial_profile(system, wavelength_um=FRAUNHOFER_D_UM, n_samples=64)
    print(f"OPD at full aperture: {opd_waves[-1]:.3f} waves "
          f"(0 = diffraction-limited; > ~0.25 waves is the classic "
          f"Rayleigh 'diffraction-limited' quarter-wave threshold)")

    opd_map = opd_map_from_radial_profile(
        (N_PUPIL, N_PUPIL), heights_mm, opd_waves,
        aperture_radius_px=N_PUPIL / 2, aperture_radius_mm=aperture_radius_mm,
    )
    aperture_mask = circular_aperture_mask((N_PUPIL, N_PUPIL), radius_px=N_PUPIL / 2)

    aberrated_pupil = pupil_function(aperture_mask, opd_map)
    aberrated_psf = psf_from_pupil(aberrated_pupil, pad_factor=PAD_FACTOR)

    diffraction_limited_pupil = pupil_function(aperture_mask, np.zeros_like(aperture_mask))
    diffraction_limited_psf = psf_from_pupil(diffraction_limited_pupil, pad_factor=PAD_FACTOR)

    def crop_center(img, size):
        cy, cx = img.shape[0] // 2, img.shape[1] // 2
        return img[cy - size:cy + size, cx - size:cx + size]

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, psf, title in [
        (axes[0], diffraction_limited_psf, "Diffraction-limited (OPD=0)"),
        (axes[1], aberrated_psf, f"Singlet, f={FOCAL_LENGTH_MM}mm f/5 (real OPD)"),
    ]:
        crop = crop_center(psf, CROP)
        ax.imshow(np.log10(crop / crop.max() + 1e-5), cmap="inferno", vmin=-4, vmax=0)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("PSF: log-scale intensity, diffraction-limited vs. real singlet spherical aberration")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "psf_singlet_vs_diffraction_limited.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
