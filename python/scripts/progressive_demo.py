#!/usr/bin/env python3
"""Demo: as-worn power maps of a progressive (Gleitsicht) lens, +3.0 D
distance, +2.0 D addition, n = 1.6. For each gaze direction (horizontal phi,
vertical theta) the eye looks through the lens and the local sphere / cylinder
the wearer experiences is computed by ray tracing (ophthalmic.local_power).

Panels: mean sphere with the object at infinity, unwanted astigmatism
(cylinder) with the object at infinity, and mean sphere with the object at
40 cm (the reading distance). The addition shows up as a sphere increase
down the corridor; the cylinder shows the Minkwitz astigmatism flanking the
corridor. Takes about half a minute.

Usage: python progressive_demo.py [output_dir]  (default: ../../assets)
"""
import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optics.ophthalmic import power_map, progressive_lens


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "assets")
    os.makedirs(out_dir, exist_ok=True)

    lens = progressive_lens(distance_power_d=3.0, add_d=2.0, refractive_index=1.6)
    phis = np.radians(np.arange(-30, 30.1, 2.5))
    thetas = np.radians(np.arange(15, -40.1, -2.5))

    s_inf, c_inf = power_map(lens, phis, thetas, object_distance_mm=None)
    s_near, _ = power_map(lens, phis, thetas, object_distance_mm=400.0)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    deg_p, deg_t = np.degrees(phis), np.degrees(thetas)
    panels = [
        (s_inf, "Mean sphere, object at infinity (D)", np.arange(2.0, 8.01, 0.5), "viridis"),
        (c_inf, "Unwanted astigmatism, object at infinity (D)", np.arange(0.0, 4.01, 0.5), "magma"),
        (s_near, "Mean sphere, object at 40 cm (D)", np.arange(1.0, 8.01, 0.5), "viridis"),
    ]
    for ax, (data, title, levels, cmap) in zip(axes, panels):
        cs = ax.contourf(deg_p, deg_t, data, levels=levels, cmap=cmap, extend="both")
        ax.contour(deg_p, deg_t, data, levels=levels, colors="k", linewidths=0.3)
        fig.colorbar(cs, ax=ax, shrink=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("horizontal gaze angle (deg)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("vertical gaze angle (deg)")
    fig.suptitle("Progressive lens as worn: +3.0 D distance, +2.0 D addition, corridor 16 mm")
    fig.tight_layout()
    out_path = os.path.join(out_dir, "progressive_lens_maps.png")
    fig.savefig(out_path, dpi=130)
    print(f"wrote {out_path}")
    i0 = int(np.argmin(np.abs(thetas - math.radians(10)))), int(np.argmin(np.abs(thetas - math.radians(-25))))
    j0 = int(np.argmin(np.abs(phis)))
    print(f"centre of the corridor: sphere {s_inf[i0[0], j0]:.2f} D (gaze +10 deg), "
          f"{s_inf[i0[1], j0]:.2f} D (gaze -25 deg) -> as-worn addition {s_inf[i0[1], j0] - s_inf[i0[0], j0]:.2f} D")
    print(f"max unwanted astigmatism within +-20 deg horizontally, theta in [-30,10]: "
          f"{np.nanmax(c_inf[np.ix_((thetas <= math.radians(10)) & (thetas >= math.radians(-30)), np.abs(phis) <= math.radians(20))]):.2f} D")


if __name__ == "__main__":
    main()
