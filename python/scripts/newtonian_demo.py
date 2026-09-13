#!/usr/bin/env python3
"""Demo: Newtonian telescope PSF -- central obstruction + spider vanes,
applied directly to the pupil mask (diffraction.py), independent of the
ray-traced primary (see systems.newtonian_telescope's docstring for why
the ray tracer alone doesn't model the physically-folded secondary path,
and why that doesn't block this demo). Shows the classic diffraction
spikes and the obstruction's characteristic ring-brightening.

Usage: python3 newtonian_demo.py [output_dir]  (default: ../../assets)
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
    spider_vane_mask,
)
from optics.systems import newtonian_telescope

N_PUPIL = 256
PAD_FACTOR = 8
CROP = 80


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "assets")
    os.makedirs(out_dir, exist_ok=True)

    telescope = newtonian_telescope(aperture_mm=200.0, focal_ratio=5.0,
                                     secondary_obstruction_ratio=0.25, n_spider_vanes=4)
    print(f"Newtonian: aperture={telescope.aperture_mm}mm, f={telescope.focal_length_mm}mm, "
          f"secondary obstruction ratio={telescope.secondary_obstruction_ratio}")

    aperture_mask = circular_aperture_mask(
        (N_PUPIL, N_PUPIL), radius_px=N_PUPIL / 2,
        obstruction_ratio=telescope.secondary_obstruction_ratio,
    )
    spider = spider_vane_mask((N_PUPIL, N_PUPIL), n_vanes=telescope.n_spider_vanes, vane_width_px=2.0)
    pupil = pupil_function(aperture_mask * spider, opd_waves=np.zeros((N_PUPIL, N_PUPIL)))
    psf = psf_from_pupil(pupil, pad_factor=PAD_FACTOR)

    unobstructed_pupil = pupil_function(
        circular_aperture_mask((N_PUPIL, N_PUPIL), radius_px=N_PUPIL / 2),
        opd_waves=np.zeros((N_PUPIL, N_PUPIL)),
    )
    unobstructed_psf = psf_from_pupil(unobstructed_pupil, pad_factor=PAD_FACTOR)

    def crop_center(img, size):
        cy, cx = img.shape[0] // 2, img.shape[1] // 2
        return img[cy - size:cy + size, cx - size:cx + size]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(aperture_mask * spider, cmap="gray")
    axes[0].set_title("Pupil: annulus + 4-vane spider", fontsize=9)
    axes[0].axis("off")

    for ax, img, title in [
        (axes[1], unobstructed_psf, "Unobstructed PSF (Airy)"),
        (axes[2], psf, "Obstructed + spider PSF"),
    ]:
        crop = crop_center(img, CROP)
        ax.imshow(np.log10(crop / crop.max() + 1e-5), cmap="inferno", vmin=-4, vmax=0)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle("Newtonian pupil obstruction + spider: diffraction spikes and ring brightening")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "newtonian_psf.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
