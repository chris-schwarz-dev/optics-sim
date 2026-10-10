#!/usr/bin/env python3
"""Demo: full pipeline for the plano-convex singlet -- ray trace -> wave
aberration on the true reference sphere (wavefront.py) -> pupil function ->
PSF (diffraction.py) -- next to the diffraction-limited (zero-OPD) Airy case
at the same scale, so the effect of the singlet's spherical aberration on
the actual image is visible, not just implied by the ray-trace numbers.

Usage: python psf_demo.py [output_dir]  (default: ../../assets)
"""
import dataclasses
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optics.diffraction import psf_from_wavefront
from optics.materials import FRAUNHOFER_D_UM
from optics.systems import plano_convex_singlet
from optics.wavefront import compute_wavefront

FOCAL_LENGTH_MM = 100.0
N_PUPIL = 256
PAD_FACTOR = 8
CROP_MM = 0.045   # half-width of the displayed field


def crop(img, pitch_mm):
    half = int(CROP_MM / pitch_mm)
    cy, cx = img.shape[0] // 2, img.shape[1] // 2
    return img[cy - half:cy + half, cx - half:cx + half]


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "assets")
    os.makedirs(out_dir, exist_ok=True)

    system = plano_convex_singlet(focal_length_mm=FOCAL_LENGTH_MM)
    wf = compute_wavefront(system, FRAUNHOFER_D_UM)
    print(f"RMS wavefront error: {wf.rms_waves():.2f} waves "
          f"(Marechal diffraction-limited threshold: 0.07 waves)")

    perfect = dataclasses.replace(wf, opd_waves=np.zeros_like(wf.opd_waves))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, w, title in [
        (axes[0], perfect, "Diffraction-limited (OPD = 0)"),
        (axes[1], wf, f"Singlet f={FOCAL_LENGTH_MM:.0f} mm f/5 (traced OPD)"),
    ]:
        psf, pitch = psf_from_wavefront(w, n=N_PUPIL, pad_factor=PAD_FACTOR)
        img = crop(psf, pitch)
        ax.imshow(np.log10(img / psf.max() + 1e-5), cmap="inferno", vmin=-4, vmax=0,
                  extent=[-CROP_MM * 1e3, CROP_MM * 1e3, -CROP_MM * 1e3, CROP_MM * 1e3])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("um")
    fig.suptitle("PSF (log intensity, common scale): diffraction-limited vs. real singlet")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "psf_singlet_vs_diffraction_limited.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
