#!/usr/bin/env python3
"""Demo: ray layouts drawn from the exact tracer's hit points.

Top: f/5 N-BK7 singlet, meridional fan at F (486 nm), d (588 nm) and C (656 nm),
with a zoomed panel at the focus showing longitudinal chromatic aberration and
spherical aberration (marginal rays crossing short of the paraxial focus).
Bottom: folded Newtonian (200 mm f/5) traced through the parabolic primary and
the 45-degree flat secondary, on-axis and off-axis.

Every drawn segment comes from trace_bundle; only the last segment is
extended (straight line) to the image plane.

Usage: python layout_demo.py [output_dir]  (default: ../../assets)
"""
import math
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optics.materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM
from optics.raytrace import field_direction, trace_bundle
from optics.systems import newtonian_telescope, plano_convex_singlet
from optics.wavefront import paraxial_focus_z

COLORS = [(FRAUNHOFER_F_UM, "tab:blue", "F 486 nm"),
          (FRAUNHOFER_D_UM, "tab:green", "d 588 nm"),
          (FRAUNHOFER_C_UM, "tab:red", "C 656 nm")]
SURFACE_STYLE = dict(color="0.25", lw=1.6)


def conic_sag(surface, r):
    c, k = surface._c_k()
    if c == 0.0:
        return np.zeros_like(r)
    return c * r**2 / (1.0 + np.sqrt(1.0 - (1.0 + k) * c**2 * r**2))


def surface_profile(surface, axis, n=200):
    """(axis coordinate, z) points of an untilted rotationally symmetric surface."""
    r = np.linspace(-surface.semi_diameter, surface.semi_diameter, n)
    return r, surface.vertex_z + conic_sag(surface, r)


def ray_paths(points, final_dir, axis, stop):
    """Per-ray polyline (axis, z) from trace hit points, last segment extended
    until stop(point, direction) gives a parameter t."""
    paths = []
    for j in range(points.shape[1]):
        pts = [p for p in points[:, j] if np.isfinite(p).all()]
        t = stop(pts[-1], final_dir[j])
        pts.append(pts[-1] + t * final_dir[j])
        pts = np.array(pts)
        paths.append((pts[:, axis], pts[:, 2]))
    return paths


def draw_singlet(ax, zoom):
    system = plano_convex_singlet(100.0, aperture_diameter_mm=20.0)
    s1, s2 = system.elements[0].surface, system.elements[1].surface
    semi = s1.semi_diameter
    f_d = paraxial_focus_z(system, wavelength_um=FRAUNHOFER_D_UM)

    # lens body: front sag profile, then back flat, closed at the edges
    y1, z1 = surface_profile(s1, 1)
    y2, z2 = surface_profile(s2, 1)
    outline_y = np.concatenate([y1, y2[::-1], y1[:1]])
    outline_z = np.concatenate([z1, z2[::-1], z1[:1]])
    for a in (ax, zoom):
        a.fill(outline_z, outline_y, color="tab:cyan", alpha=0.15, lw=0)
        a.plot(outline_z, outline_y, **SURFACE_STYLE)

    heights = np.linspace(-0.92 * semi, 0.92 * semi, 9)
    z_end = f_d + 8.0
    for wl, color, label in COLORS:
        origins = np.stack([np.zeros_like(heights), heights, np.full_like(heights, -25.0)], axis=1)
        res = trace_bundle(origins, np.tile([0.0, 0.0, 1.0], (len(heights), 1)), wl, system)
        paths = ray_paths(res.points, res.final_dir, 1, lambda p, d: (z_end - p[2]) / d[2])
        for i, (y, z) in enumerate(paths):
            kw = dict(color=color, lw=0.8, alpha=0.85, label=label if i == 0 else None)
            ax.plot(z, y, **kw)
            zoom.plot(z, y, **kw)
        zoom.axvline(paraxial_focus_z(system, wavelength_um=wl), color=color, ls=":", lw=1)

    ax.axhline(0, color="0.6", lw=0.5, ls="--")
    ax.set_xlim(-25, z_end)
    ax.set_ylim(-semi * 1.6, semi * 1.6)
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Singlet, N-BK7, f = 100 mm, f/5: traced rays at three wavelengths", fontsize=10)
    ax.legend(loc="lower left", fontsize=8)

    zoom.set_xlim(f_d - 3.2, f_d + 1.2)
    zoom.set_ylim(-0.25, 0.25)
    zoom.set_xlabel("z (mm)")
    zoom.set_ylabel("y (mm)")
    zoom.set_title("Focus, zoomed (dotted: paraxial focus per color)", fontsize=9)
    ax.indicate_inset_zoom(zoom, edgecolor="0.4")


def draw_newtonian(ax):
    tel = newtonian_telescope(200.0, 5.0, secondary_obstruction_ratio=0.25)
    primary = tel.folded_system.elements[0].surface
    secondary = tel.folded_system.elements[1].surface
    a, f = tel.aperture_mm / 2.0, tel.focal_length_mm
    focus_x = tel.focus_point[0]
    r_sec = tel.secondary_projected_radius_mm

    x, z = surface_profile(primary, 0)
    ax.plot(z, x, **SURFACE_STYLE)
    # 45-degree flat: the surface's local x axis, rotated into the global frame
    u = secondary.rotation @ np.array([1.0, 0.0, 0.0])
    half = secondary.semi_diameter
    ends = np.array([secondary.vertex - half * u, secondary.vertex + half * u])
    ax.plot(ends[:, 2], ends[:, 0], **SURFACE_STYLE)
    # tube outline, for scale
    tube_z = (-f - 0.15 * f, 15.0)
    for side in (-1, 1):
        ax.plot(tube_z, (side * (a + 12),) * 2, color="0.8", lw=1)

    fields = [(0.0, "tab:blue", "on-axis"), (math.radians(0.4), "tab:orange", "0.4 deg off-axis")]
    xs = np.concatenate([np.linspace(-0.95 * a, -1.05 * r_sec, 4), np.linspace(1.05 * r_sec, 0.95 * a, 4)])
    for angle, color, label in fields:
        d = field_direction(0.0, angle)          # tilt in the x-z plane (the fold plane)
        start_z = -1.12 * f
        origins = np.stack([xs + (start_z - 0.0) * d[0] / d[2], np.zeros_like(xs), np.full_like(xs, start_z)], axis=1)
        res = trace_bundle(origins, np.tile(d, (len(xs), 1)), FRAUNHOFER_D_UM, tel.folded_system)
        paths = ray_paths(res.points, res.final_dir, 0, lambda p, dd: (focus_x + 40.0 - p[0]) / dd[0])
        for i, (px, pz) in enumerate(paths):
            if res.valid[i]:
                ax.plot(pz, px, color=color, lw=0.8, alpha=0.85, label=label if i == 0 else None)

    ax.plot([tel.focus_point[2]], [focus_x], "k+", ms=10)
    ax.annotate("focus", (tel.focus_point[2], focus_x), xytext=(10, 6), textcoords="offset points", fontsize=8)
    ax.annotate("parabolic primary", (primary.vertex_z, a), xytext=(-150, 30),
                textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="-", color="0.4"))
    ax.annotate("45 deg flat secondary", (secondary.vertex_z, 0), xytext=(-140, -40),
                textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="-", color="0.4"))
    ax.set_aspect("equal")
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("x (mm)")
    ax.set_title("Folded Newtonian, 200 mm f/5: primary + 45 deg secondary, traced (central rays hidden by the secondary omitted)",
                 fontsize=10)
    ax.legend(loc="lower left", fontsize=8)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "..", "assets")
    os.makedirs(out_dir, exist_ok=True)

    fig = plt.figure(figsize=(12, 8.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.1, 1], height_ratios=[1, 1.1])
    draw_singlet(fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]))
    draw_newtonian(fig.add_subplot(gs[1, :]))
    fig.tight_layout()
    out_path = os.path.join(out_dir, "ray_layout.png")
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
