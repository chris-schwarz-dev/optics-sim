#!/usr/bin/env python3
"""Demo: longitudinal chromatic aberration -- where F (486 nm), d (588 nm) and
C (656 nm) rays focus, for the N-BK7 singlet vs. the N-BK7/N-F2 achromatic
doublet (same 100 mm focal length). Plots the meridional ray fan: ray position
at the d-line paraxial focus plane vs. pupil height, one curve per color.

Usage: python chromatic_demo.py [output_dir]  (default: ../../assets)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optics.materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM
from optics.raytrace import point_at_z, trace_heights
from optics.systems import achromatic_doublet, plano_convex_singlet
from optics.wavefront import paraxial_focus_z

COLORS = [(FRAUNHOFER_F_UM, "tab:blue", "F 486 nm"),
          (FRAUNHOFER_D_UM, "tab:green", "d 588 nm"),
          (FRAUNHOFER_C_UM, "tab:red", "C 656 nm")]


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "assets")
    os.makedirs(out_dir, exist_ok=True)

    systems = [("Singlet N-BK7, f/5", plano_convex_singlet(100.0, aperture_diameter_mm=20.0)),
               ("Doublet N-BK7 + N-F2, f/10", achromatic_doublet(100.0))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    for ax, (title, system) in zip(axes, systems):
        semi = system.elements[0].surface.semi_diameter
        focus_z = paraxial_focus_z(system, wavelength_um=FRAUNHOFER_D_UM)
        heights = np.linspace(-0.95 * semi, 0.95 * semi, 41)
        for wl, color, label in COLORS:
            fan = trace_heights(system, 0.0, [wl], list(heights))[wl]
            y = [point_at_z(r.path[-1], r.final_direction, focus_z)[1] * 1e3 for r in fan]
            ax.plot(heights / semi, y, color=color, label=label)
            dz = paraxial_focus_z(system, wavelength_um=wl) - focus_z
            print(f"{title}: {label} paraxial focus shift vs d: {dz:+.3f} mm")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("normalized pupil height")
        ax.set_ylabel("ray position at d-line paraxial focus (um)")
        ax.legend(fontsize=8)
    fig.suptitle("Chromatic + spherical aberration ray fans (a perfect, achromatic lens: flat line at 0)")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "chromatic_singlet_vs_doublet.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
