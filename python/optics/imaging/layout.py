"""Lens cross-section drawing (matplotlib) for a LensConfig: true surface
profiles (base conic + asphere) out to each clear aperture, element edges,
the stop, the sensor, and real aimed ray bundles for a few fields."""

import math

import numpy as np

from ..materials import FRAUNHOFER_D_UM
from ..surfaces import EvenAsphereSurface
from .rays import launch, sensor_hits
from .analysis import _cache

FIELD_COLOURS = ("#1f77b4", "#2ca02c", "#d62728", "#9467bd")


def _sag(surface, y):
    if isinstance(surface, EvenAsphereSurface):
        return surface.sag(np.zeros_like(y), y)
    c, k = surface._c_k()
    if c == 0.0:
        return np.zeros_like(y)
    arg = np.clip(1 - (1 + k) * c * c * y * y, 0.0, None)
    return c * y * y / (1 + np.sqrt(arg))


def _reach(surface, sd):
    """Clear aperture, limited to what the surface shape can reach."""
    c, k = surface._c_k()
    if c != 0.0 and 1 + k > 0:
        sd = min(sd, 0.995 / (abs(c) * math.sqrt(1 + k)))
    return sd


def surface_profile(surface, sd, n=41):
    y = np.linspace(-sd, sd, n)
    return surface.vertex_z + _sag(surface, y), y


def draw_layout(ax, cfg, rel_fields=(0.0, 0.7, 1.0), n_rays=7, colours=FIELD_COLOURS, glass_colour="#9ecae1",
                show_rays=True, highlight=(), highlight_colour="#f2a541", ray_alpha=1.0):
    """Draw the lens. `highlight`: front-surface indices of elements to fill
    in `highlight_colour`. Returns {front surface index: (z centre, rim height)}
    for labelling the elements."""
    ax.clear()
    outlines = {}
    lens = cfg.lens
    els = cfg.system.elements
    sds = []
    for i, el in enumerate(els):
        sd = el.surface.semi_diameter
        sds.append(min(sd, 60.0))
    # elements: fill between a glass-entering surface and the next surface
    for i, sp in enumerate(lens.surfaces[:-1]):
        if sp.glass is None or i + 1 >= len(els):
            continue
        s1, s2 = els[i].surface, els[i + 1].surface
        # each face to its own clear aperture; a flat annulus steps out to
        # the common rim (as lens drawings show mounting flats)
        a1, a2 = _reach(s1, sds[i]), _reach(s2, sds[i + 1])
        h = max(a1, a2)
        z1, y1 = surface_profile(s1, a1)
        z2, y2 = surface_profile(s2, a2)
        e1 = s1.vertex_z + _sag(s1, np.array([a1]))[0]
        e2 = s2.vertex_z + _sag(s2, np.array([a2]))[0]
        # outline: front profile up, flat out to the rim, across the edge,
        # flat in to the rear profile, rear profile down, and back again
        zs = np.concatenate([z1, [e1, e2, e2], z2[::-1], [e2, e2, e1, e1]])
        ys = np.concatenate([y1, [h, h, a2], y2[::-1], [-a2, -h, -h, -a1]])
        is_cover = "cover" in (sp.glass.name or "")
        fill = highlight_colour if i in highlight else ("#d9d9d9" if is_cover else glass_colour)
        ax.fill(zs, ys, color=fill, alpha=0.9 if i in highlight else 0.8, lw=0)
        outlines[i] = (0.5 * (np.min(zs) + np.max(zs)), h)
        ax.plot(zs, ys, color="#3a3a3a", lw=0.6)
    # stop
    st = els[cfg.stop_index].surface
    zstop = st.vertex_z
    big = max(sds) * 1.08
    ax.plot([zstop, zstop], [cfg.stop_radius, big], color="k", lw=2)
    ax.plot([zstop, zstop], [-cfg.stop_radius, -big], color="k", lw=2)
    # sensor
    hmax = lens.max_image_height
    ax.plot([cfg.sensor_z, cfg.sensor_z], [-hmax, hmax], color="#444", lw=3)

    if show_rays:
        fc = _cache(cfg)
        py = np.linspace(-1, 1, n_rays) * 0.995
        pupil = np.column_stack([np.zeros(n_rays), py])
        for k, rf in enumerate(rel_fields):
            h = rf * hmax
            try:
                o, d = fc.rays(h, pupil, ("layout", n_rays))
            except ValueError:
                continue
            xy, res = sensor_hits(cfg, o, d, FRAUNHOFER_D_UM)
            pts = res.points          # (n_el + 1, N, 3)
            col = colours[k % len(colours)]
            z_start = -0.08 * cfg.sensor_z - 5.0
            for r in range(len(o)):
                path = pts[1:, r, :]
                good = np.isfinite(path[:, 2])
                zz, yy = list(path[good, 2]), list(path[good, 1])
                if not zz:
                    continue
                # incoming segment from a short distance in front of the lens
                d0 = d[r]
                t0 = (z_start - zz[0]) / d0[2]
                zz.insert(0, z_start)
                yy.insert(0, yy[0] + t0 * d0[1])
                if res.valid[r]:
                    zz.append(cfg.sensor_z)
                    yy.append(xy[r, 1])
                ax.plot(zz, yy, color=col, lw=0.6, alpha=(0.9 if res.valid[r] else 0.35) * ray_alpha)
    ax.set_aspect("equal")
    ax.axhline(0, color="#999", lw=0.4, ls=(0, (6, 4)))
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("y (mm)")
    return outlines
