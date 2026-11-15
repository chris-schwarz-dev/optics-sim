"""Computation + plotting for the app's tabs. `compute_*` functions run in a
worker thread and return plain data; `draw_*` functions run on the GUI thread
and only plot that data."""

import math

import numpy as np

from optics.imaging import analysis as A
from optics.imaging.layout import draw_layout
from optics.materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM, FRAUNHOFER_G_UM

WL_COLOURS = {FRAUNHOFER_G_UM: "#7b3fbf", FRAUNHOFER_F_UM: "#1f77b4", FRAUNHOFER_D_UM: "#2ca02c",
              FRAUNHOFER_C_UM: "#d62728"}
WL_NAMES = {FRAUNHOFER_G_UM: "g 436", FRAUNHOFER_F_UM: "F 486", FRAUNHOFER_D_UM: "d 588",
            FRAUNHOFER_C_UM: "C 656"}
SPOT_FIELDS = (0.0, 0.5, 0.7, 1.0)
BANDS = {
    "Visible (photopic)": A.PHOTOPIC,
    "d line (588 nm)": ((FRAUNHOFER_D_UM, 1.0),),
    "Red channel": A.RGB_BANDS["R"],
    "Green channel": A.RGB_BANDS["G"],
    "Blue channel": A.RGB_BANDS["B"],
}


def _style(ax, title):
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(True, lw=0.3, alpha=0.5)


# --- layout -------------------------------------------------------------------

def draw_layout_tab(fig, cfg):
    fig.clear()
    ax = fig.add_subplot(111)
    try:
        draw_layout(ax, cfg)
    except Exception as e:     # an unreachable corner field must not kill the view
        ax.text(0.5, 0.5, f"layout failed: {e}", transform=ax.transAxes, ha="center")
    st = cfg.state
    dist = "infinity" if st.object_distance is None else f"{st.object_distance / 1000:.3g} m"
    ax.set_title(f"{cfg.lens.name}   f = {cfg.efl:.1f} mm   F/{cfg.first.f_number:.2g}   focus {dist}",
                 fontsize=10)
    fig.tight_layout()


# --- aberrations -------------------------------------------------------------------

def compute_aberrations(cfg, rel_field):
    h = rel_field * cfg.lens.max_image_height
    out = {"spots": A.spot_diagram(cfg, SPOT_FIELDS), "fans": A.ray_fans(cfg, h), "fan_field": h}
    out["field_curves"] = A.field_curves(cfg)
    out["distortion"] = A.distortion(cfg)
    out["lateral"] = A.lateral_colour(cfg)
    out["longitudinal"] = A.longitudinal_colour(cfg)
    out["ri"] = A.relative_illumination(cfg)
    return out


def draw_aberrations(fig, data):
    fig.clear()
    gs = fig.add_gridspec(3, 4, hspace=0.55, wspace=0.4)
    spots = data["spots"]
    lim = max(max((np.abs(p).max() if len(p) else 0) for p in s.xy.values()) for s in spots) * 1e3
    lim = max(lim, 5.0) * 1.1
    for k, s in enumerate(spots):
        ax = fig.add_subplot(gs[0, k])
        for wl, p in s.xy.items():
            ax.plot(p[:, 0] * 1e3, p[:, 1] * 1e3, ".", ms=1.2, color=WL_COLOURS.get(wl, "k"))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        _style(ax, f"spot {s.image_height:.1f} mm  rms {s.rms_um:.1f} um")
        ax.set_xlabel("x (um)", fontsize=7)
    # field curves
    hs, zt, zs = data["field_curves"]
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(zt * 1e3, hs, color="#d62728", label="tangential")
    ax.plot(zs * 1e3, hs, color="#1f77b4", label="sagittal")
    ax.axvline(0, color="k", lw=0.5)
    _style(ax, "field curvature / astigmatism")
    ax.set_xlabel("focus vs sensor (um)", fontsize=7)
    ax.set_ylabel("image height (mm)", fontsize=7)
    ax.legend(fontsize=6)
    # distortion
    hs, dist = data["distortion"]
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(dist, hs, color="k")
    ax.axvline(0, color="k", lw=0.5)
    _style(ax, "distortion")
    ax.set_xlabel("%", fontsize=7)
    # lateral colour
    hs, lat = data["lateral"]
    ax = fig.add_subplot(gs[1, 2])
    for wl, v in lat.items():
        ax.plot(v, hs, color=WL_COLOURS.get(wl, "k"), label=f"{WL_NAMES.get(wl, wl)} - d")
    ax.axvline(0, color="k", lw=0.5)
    _style(ax, "lateral colour")
    ax.set_xlabel("um", fontsize=7)
    ax.legend(fontsize=6)
    # relative illumination
    hs, ri, frac = data["ri"]
    ax = fig.add_subplot(gs[1, 3])
    ax.plot(hs, ri, color="k", label="relative illumination")
    ax.plot(hs, frac, color="#888", ls="--", label="unvignetted pupil")
    ax.set_ylim(0, 1.1)
    _style(ax, "illumination (%.2f EV corner)" % (math.log2(max(ri[-1], 1e-6))))
    ax.set_xlabel("image height (mm)", fontsize=7)
    ax.legend(fontsize=6)
    # ray fans
    fans = data["fans"]
    for k, key in enumerate(("tangential", "sagittal")):
        ax = fig.add_subplot(gs[2, k])
        for wl, v in fans[key].items():
            ax.plot(fans["pupil"], v, color=WL_COLOURS.get(wl, "k"), lw=1)
        ax.axhline(0, color="k", lw=0.5)
        _style(ax, f"{key} fan @ {data['fan_field']:.1f} mm")
        ax.set_xlabel("pupil", fontsize=7)
        ax.set_ylabel("um", fontsize=7)
    # longitudinal colour
    wl, dz = data["longitudinal"]
    ax = fig.add_subplot(gs[2, 2])
    ax.plot(dz, wl * 1e3, color="k")
    ax.axvline(0, color="k", lw=0.5)
    _style(ax, "longitudinal colour (paraxial)")
    ax.set_xlabel("focus vs sensor (um)", fontsize=7)
    ax.set_ylabel("nm", fontsize=7)


# --- PSF / MTF -------------------------------------------------------------------

MTF_FIELDS = (0.0, 0.3, 0.5, 0.7, 0.85, 1.0)


def compute_psf_mtf(cfg, rel_field, band, pixel_um, use_pixel_mtf, progress=None):
    """One polychromatic PSF per field (shared by the MTF curves and the
    MTF-across-field plot), plus a through-focus scan at the selected field."""
    hmax = cfg.lens.max_image_height
    pix = pixel_um if use_pixel_mtf else None
    nyq = 1.0 / (2 * pixel_um * 1e-3)
    freqs = (10, 20, 40, round(nyq))
    fields = sorted(set(MTF_FIELDS) | {rel_field})
    psfs, curves = {}, {}
    for k, rf in enumerate(fields):
        psf, pitch, info = A.polychromatic_psf(cfg, rf * hmax, band=band)
        psfs[rf] = (psf, pitch, info)
        curves[rf] = A.mtf_curves(psf, pitch, pix)
        if progress:
            progress(0.7 * (k + 1) / len(fields))
    hs = np.array([rf * hmax for rf in MTF_FIELDS])
    vs = {f: (np.array([np.interp(f, curves[rf][0], curves[rf][1]) for rf in MTF_FIELDS]),
              np.array([np.interp(f, curves[rf][0], curves[rf][2]) for rf in MTF_FIELDS])) for f in freqs}
    h = rel_field * hmax
    # through focus: the three main wavelengths of the band are enough here
    tf_band = tuple(sorted(band, key=lambda wb: -wb[1])[:3])
    tf = A.through_focus_mtf(cfg, h, freq=40.0, defocus_um=np.linspace(-45, 45, 7), band=tf_band)
    wf = A.wavefront(cfg, h)
    opd, mask, _ = wf.to_grid(96)
    psf, pitch, info = psfs[rel_field]
    shown = {rf * hmax: curves[rf] for rf in SPOT_FIELDS}
    return dict(psf=psf, pitch=pitch, info=info, curves=shown, mtf_field=(hs, vs), nyquist=nyq,
                through=tf, opd=np.where(mask > 0, opd, np.nan), field=h,
                diff_limit=(cfg.first.working_f_number,))


def draw_psf_mtf(fig, data):
    fig.clear()
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)
    psf, pitch = data["psf"], data["pitch"]
    n = psf.shape[0]
    ext = n * pitch * 1e3 / 2
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(np.log10(psf / psf.max() + 1e-5), origin="lower", cmap="inferno", vmin=-4, vmax=0,
              extent=[-ext, ext, -ext, ext])
    _style(ax, f"PSF (log) @ {data['field']:.1f} mm")
    ax.set_xlabel("x (um)", fontsize=7)
    ax.grid(False)
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(psf / psf.max(), origin="lower", cmap="magma", extent=[-ext, ext, -ext, ext])
    _style(ax, "PSF (linear)")
    ax.set_xlim(-ext / 3, ext / 3)
    ax.set_ylim(-ext / 3, ext / 3)
    ax.grid(False)
    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(data["opd"], origin="lower", cmap="RdBu_r")
    fig.colorbar(im, ax=ax, fraction=0.046)
    rms = data["info"]["rms_waves"]
    _style(ax, "wavefront (d, waves)")
    ax.set_xticks([])
    ax.set_yticks([])
    # MTF curves
    ax = fig.add_subplot(gs[1, 0])
    cols = ("#000000", "#1f77b4", "#2ca02c", "#d62728")
    nyq = data["nyquist"]
    for (h, (nu, sag, tan)), c in zip(data["curves"].items(), cols):
        m = nu <= 1.3 * nyq
        ax.plot(nu[m], sag[m], color=c, lw=1, label=f"{h:.1f} mm S")
        ax.plot(nu[m], tan[m], color=c, lw=1, ls="--", label=f"{h:.1f} mm T")
    ax.axvline(nyq, color="#999", lw=0.8, ls=":")
    ax.set_ylim(0, 1.02)
    _style(ax, "MTF (solid S, dashed T; dotted = Nyquist)")
    ax.set_xlabel("lp/mm", fontsize=7)
    ax.legend(fontsize=5, ncol=2)
    # MTF vs field
    ax = fig.add_subplot(gs[1, 1])
    hs, vs = data["mtf_field"]
    for (f, (s, t)), c in zip(vs.items(), cols):
        ax.plot(hs, s, color=c, label=f"{f} lp/mm S")
        ax.plot(hs, t, color=c, ls="--")
    ax.set_ylim(0, 1.02)
    _style(ax, "MTF across the field")
    ax.set_xlabel("image height (mm)", fontsize=7)
    ax.legend(fontsize=6)
    # through focus
    ax = fig.add_subplot(gs[1, 2])
    dz, s, t = data["through"]
    ax.plot(dz, s, color="k", label="S")
    ax.plot(dz, t, color="k", ls="--", label="T")
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_ylim(0, 1.02)
    _style(ax, f"through focus @ 40 lp/mm, {data['field']:.1f} mm")
    ax.set_xlabel("sensor shift (um)", fontsize=7)
    ax.legend(fontsize=6)


# --- readout ---------------------------------------------------------------------

def readout_text(cfg):
    try:
        s = A.summary(cfg)
    except Exception as e:
        return f"(summary unavailable: {e})"
    lines = []
    for k, v in s.items():
        if v is None:
            continue
        lines.append(f"{k:<26s} {v:9.3f}" if isinstance(v, (int, float, np.floating)) else f"{k}: {v}")
    lines.append("")
    lines.append("variable gaps (mm)")
    for g, v in cfg.gaps.items():
        lines.append(f"  gap {g:<21s} {v:9.3f}")
    return "\n".join(lines)
