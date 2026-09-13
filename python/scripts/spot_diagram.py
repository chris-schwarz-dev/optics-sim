#!/usr/bin/env python3
"""Demo: spot diagram for the plano-convex singlet -- where rays at
increasing aperture height actually land relative to the paraxial focus,
i.e. a direct visualization of the spherical aberration confirmed
numerically in test_raytrace.py.

Usage: python3 spot_diagram.py [output_dir]  (default: ../../assets)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optics.materials import FRAUNHOFER_D_UM
from optics.raytrace import point_at_z, trace_heights
from optics.systems import plano_convex_singlet
from optics.wavefront import paraxial_focus_z

FOCAL_LENGTH_MM = 100.0


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "assets")
    os.makedirs(out_dir, exist_ok=True)

    system = plano_convex_singlet(focal_length_mm=FOCAL_LENGTH_MM)
    aperture = system.elements[0].surface.semi_diameter
    focus_z = paraxial_focus_z(system, wavelength_um=FRAUNHOFER_D_UM)

    heights = np.linspace(-0.99 * aperture, 0.99 * aperture, 41)
    fan = trace_heights(system, field_angle=0.0, wavelengths_um=[FRAUNHOFER_D_UM],
                         heights=list(heights))[FRAUNHOFER_D_UM]

    ys_at_paraxial_focus = []
    for r in fan:
        pt = point_at_z(r.path[-1], r.final_direction, focus_z)
        ys_at_paraxial_focus.append(pt[1])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(heights, ys_at_paraxial_focus, s=10)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_xlabel("ray height at lens (mm)")
    ax.set_ylabel("ray position at paraxial focus plane (mm)")
    ax.set_title(f"Spot diagram at paraxial focus: singlet f={FOCAL_LENGTH_MM}mm f/5\n"
                 "(a perfect lens would put every point at y=0)")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "spot_diagram_singlet.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
