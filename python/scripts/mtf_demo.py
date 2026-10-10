#!/usr/bin/env python3
"""Demo: MTF curves from the ray-trace -> OPD -> FFT pipeline, against the
closed-form diffraction limit. Shows how an obstruction, spherical aberration
(singlet vs. doublet) and off-axis coma cost contrast.

Usage: python mtf_demo.py [output_dir]  (default: ../../assets)
"""
import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optics.diffraction import diffraction_limited_mtf, mtf_axis_slices, psf_from_wavefront
from optics.systems import achromatic_doublet, newtonian_telescope, plano_convex_singlet
from optics.wavefront import compute_wavefront

WL = 0.55


def curve(wf, **kw):
    psf, pitch = psf_from_wavefront(wf, n=256, pad_factor=4, **kw)
    return mtf_axis_slices(psf, pitch)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "assets")
    os.makedirs(out_dir, exist_ok=True)

    newt = newtonian_telescope(200.0, 5.0)
    clear = compute_wavefront(newt.system, WL)
    coma = compute_wavefront(newt.system, WL, field_angle_y=math.radians(0.1))
    singlet = compute_wavefront(plano_convex_singlet(100.0, aperture_diameter_mm=20.0), WL)
    doublet = compute_wavefront(achromatic_doublet(100.0), WL)
    nu_c = 2 * clear.na_image / (WL * 1e-3)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    nu, mx, _ = curve(clear)
    ax.plot(nu / nu_c, diffraction_limited_mtf(nu, WL, clear.na_image), "k--", label="analytic diffraction limit")
    ax.plot(nu / nu_c, mx, label="f/5 paraboloid (FFT)")
    nu, mx, _ = curve(clear, obstruction_ratio=0.25)
    ax.plot(nu / nu_c, mx, label="+ 25% central obstruction")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("spatial frequency / cutoff")
    ax.set_ylabel("MTF")
    ax.set_title("Diffraction limit and central obstruction", fontsize=10)
    ax.legend(fontsize=8)

    ax = axes[1]
    for wf, label in [(singlet, f"f/5 singlet ({singlet.rms_waves():.1f} waves RMS)"),
                      (doublet, f"f/10 doublet ({doublet.rms_waves():.3f} waves RMS)")]:
        nu, mx, _ = curve(wf)
        c = 2 * wf.na_image / (WL * 1e-3)
        ax.plot(nu / c, mx, label=label)
        ax.plot(nu / c, diffraction_limited_mtf(nu, WL, wf.na_image), ":", color="gray")
    nu, mx, my = curve(coma)
    ax.plot(nu / nu_c, mx, label="paraboloid 0.1 deg off-axis, axis 1")
    ax.plot(nu / nu_c, my, label="paraboloid 0.1 deg off-axis, axis 2")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("spatial frequency / own cutoff")
    ax.set_title("Aberrations (dotted: each system's diffraction limit)", fontsize=10)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = os.path.join(out_dir, "mtf_comparison.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
