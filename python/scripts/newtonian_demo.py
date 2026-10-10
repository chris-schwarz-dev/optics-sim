#!/usr/bin/env python3
"""Demo: Newtonian telescope PSF through the real folded optical path
(parabolic primary + 45-degree flat secondary), with the secondary's central
obstruction and a 4-vane spider applied as pupil masks. Shows the diffraction
spikes, the obstruction's ring brightening, and what a small field angle does
(coma, from the exact off-axis wavefront).

Usage: python newtonian_demo.py [output_dir]  (default: ../../assets)
"""
import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optics.diffraction import psf_from_wavefront
from optics.systems import newtonian_telescope
from optics.wavefront import compute_wavefront

N_PUPIL = 256
PAD_FACTOR = 8
WAVELENGTH_UM = 0.55
CROP_AIRY = 14      # half-width of the display in units of the Airy radius


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "assets")
    os.makedirs(out_dir, exist_ok=True)

    t = newtonian_telescope(aperture_mm=200.0, focal_ratio=5.0,
                            secondary_obstruction_ratio=0.25, n_spider_vanes=4)
    print(f"Newtonian D={t.aperture_mm} mm f/{t.focal_length_mm / t.aperture_mm:.0f}; "
          f"secondary obstruction {t.secondary_obstruction_ratio:.0%}, focus at {t.focus_point}")

    kw = dict(n=N_PUPIL, pad_factor=PAD_FACTOR)
    mask_kw = dict(obstruction_ratio=t.secondary_obstruction_ratio, n_vanes=t.n_spider_vanes,
                   vane_width_fraction=0.02)

    on_axis = compute_wavefront(t.folded_system, WAVELENGTH_UM)
    field = math.radians(0.1)
    off_axis = compute_wavefront(t.folded_system, WAVELENGTH_UM, field_angle_y=field)
    print(f"RMS wavefront: on-axis {on_axis.rms_waves():.4f} waves, "
          f"{math.degrees(field):.1f} deg off-axis {off_axis.rms_waves():.2f} waves (coma)")

    panels = [
        ("Unobstructed, on-axis (Airy)", psf_from_wavefront(on_axis, **kw)),
        ("Secondary + 4-vane spider, on-axis", psf_from_wavefront(on_axis, **kw, **mask_kw)),
        (f"Same, {math.degrees(field):.1f} deg off-axis (coma)", psf_from_wavefront(off_axis, **kw, **mask_kw)),
    ]
    airy_mm = 1.22 * WAVELENGTH_UM * 1e-3 * 5.0

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (title, (psf, pitch)) in zip(axes, panels):
        half = int(CROP_AIRY * airy_mm / pitch)
        cy, cx = psf.shape[0] // 2, psf.shape[1] // 2
        img = psf[cy - half:cy + half, cx - half:cx + half]
        ext = CROP_AIRY * airy_mm * 1e3
        ax.imshow(np.log10(img / psf.max() + 1e-5), cmap="inferno", vmin=-4, vmax=0,
                  extent=[-ext, ext, -ext, ext])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("um")
    fig.suptitle("Newtonian PSF through the folded path (log intensity): rings, spider spikes, coma")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "newtonian_psf.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
