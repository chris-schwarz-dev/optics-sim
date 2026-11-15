"""Image simulation: what the configured lens does to a scene.

The scene is the *ideal* image (a perfect rectilinear projection filling
the sensor). Per colour channel the simulated sensor image is

    I_out(x) = RI(r) * sum_k w_k(x) [ I_dist * PSF_k ](x)

* I_dist: the scene resampled through the lens's real distortion (d-line
  chief-ray height against the ideal height, analysis.distortion). Lateral
  colour is not mapped here: it is carried by the PSFs, which are centred on
  the d-line chief ray, so a channel's PSF is displaced by its own lateral
  colour.
* PSF_k: polychromatic PSF of the channel (analysis.RGB_BANDS weighting) at
  tile k. The lens is rotationally symmetric, so PSFs are computed once at a
  few radii along +y and, per tile, interpolated in radius and rotated to the
  tile's azimuth. They are integrated over the pixel (fine PSF summed over
  each pixel's area = 100%-fill pixel aperture).
* w_k: bilinear partition-of-unity weights of a tile grid -- the standard
  "interpolated piecewise-constant PSF" model for spatially varying blur
  (Nagy & O'Leary, SIAM J. Sci. Comput. 19, 1998).
* RI(r): relative illumination (analysis.relative_illumination).

`render` simulates the full sensor at a reduced pixel count (preview);
`render_crop` simulates a patch at the native pixel pitch, where sharpness
can be judged.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates, rotate
from scipy.signal import fftconvolve

from . import analysis as A

MFT_PIXEL_UM = 3.34          # 20 MP Micro Four Thirds sensor (5184 x 3888 on 17.3 x 13 mm)


@dataclass
class PsfTable:
    radii_mm: np.ndarray            # (K,) radial positions
    psfs: dict                      # channel -> (K, n, n) pixel-integrated PSFs (sum 1)
    pixel_mm: float


def psf_table(cfg, pixel_um, rel_radii=(0.0, 0.3, 0.5, 0.7, 0.85, 1.0), window_px=None, oversample=6,
              progress=None):
    """Pixel-integrated per-channel PSFs at several radii along +y."""
    if window_px is None:
        window_px = 9 if pixel_um > 8 else 21
    fine_um = pixel_um / oversample
    fine_n = window_px * oversample
    radii = np.array(A.field_heights(cfg, rel_radii))
    out = {ch: [] for ch in A.RGB_BANDS}
    steps = len(radii) * len(A.RGB_BANDS)
    k = 0
    for r in radii:
        for ch, band in A.RGB_BANDS.items():
            psf, _, _ = A.polychromatic_psf(cfg, r, band=band, out_n=fine_n, out_pitch_um=fine_um)
            # integrate over each pixel (box sum); the fine grid centre (index
            # fine_n // 2) must land on a pixel centre
            off = oversample // 2
            pad = np.pad(psf, ((off, oversample - off), (off, oversample - off)))
            n = window_px
            binned = pad[:n * oversample, :n * oversample].reshape(n, oversample, n, oversample).sum(axis=(1, 3))
            out[ch].append(binned / binned.sum())
            k += 1
            if progress:
                progress(k / steps)
    return PsfTable(radii, {ch: np.array(v) for ch, v in out.items()}, pixel_um * 1e-3)


def _psf_at(table: PsfTable, ch, x, y):
    """PSF at sensor position (x, y): radial interpolation + rotation."""
    r = math.hypot(x, y)
    rr = table.radii_mm
    i = int(np.clip(np.searchsorted(rr, r) - 1, 0, len(rr) - 2))
    t = float(np.clip((r - rr[i]) / (rr[i + 1] - rr[i]), 0.0, 1.0))
    p = (1 - t) * table.psfs[ch][i] + t * table.psfs[ch][i + 1]
    if r > 1e-9:
        # table PSFs are for a field along +y (array rows = +y); rotate the
        # +y axis onto the direction of (x, y). Array row index grows with +y,
        # so in (col, row) = (x, y) coordinates this is a rotation by
        # phi = atan2(x, y) measured from +y toward +x -> ndimage angle -phi deg
        # with axes (row, col) = (y, x).
        phi = math.degrees(math.atan2(x, y))
        p = rotate(p, -phi, reshape=False, order=1, mode="constant")
        p = np.clip(p, 0, None)
    s = p.sum()
    return p / s if s > 0 else p


def distortion_map(cfg, n=41):
    """(ideal height, real height) samples of the d-line chief ray."""
    hs, dist = A.distortion(cfg, n=n)
    ideal = hs / (1 + dist / 100.0)
    ideal[0] = 0.0
    return ideal, hs


def _remap(img, cfg, xs, ys, scene_extent):
    """Resample the scene (filling the ideal sensor rectangle scene_extent =
    (w, h) mm) at the ideal positions of real sensor points (xs, ys)."""
    ideal, real = distortion_map(cfg)
    r = np.hypot(xs, ys)
    r_ideal = np.interp(r, real, ideal, right=np.nan)
    # beyond the traced corner: extrapolate linearly
    slope = (ideal[-1] - ideal[-2]) / (real[-1] - real[-2])
    r_ideal = np.where(np.isnan(r_ideal), ideal[-1] + (r - real[-1]) * slope, r_ideal)
    scale = np.where(r > 1e-12, r_ideal / np.maximum(r, 1e-12), ideal[1] / real[1] if real[1] else 1.0)
    xi, yi = xs * scale, ys * scale
    h_px, w_px = img.shape[:2]
    w, h = scene_extent
    col = (xi / w + 0.5) * w_px - 0.5
    row = (0.5 - yi / h) * h_px - 0.5           # image rows run downward, sensor y upward
    out = np.stack([map_coordinates(img[..., c], [row, col], order=1, mode="nearest")
                    for c in range(img.shape[2])], axis=-1)
    return out


def _ri_map(cfg, xs, ys):
    hs, ri, _ = A.relative_illumination(cfg, rel_fields=np.linspace(0, 1, 9))
    r = np.hypot(xs, ys)
    return np.interp(r, hs, ri)


def _blur(channel, table, ch, xs, ys, tiles):
    """Spatially varying convolution with bilinearly blended tile PSFs."""
    h, w = channel.shape
    ty, tx = tiles
    cy = np.linspace(0, h - 1, ty)
    cx = np.linspace(0, w - 1, tx)
    out = np.zeros_like(channel)
    # bilinear hat weights along each axis
    def hats(n_px, centers):
        idx = np.arange(n_px)
        wts = []
        for k, c in enumerate(centers):
            left = centers[k - 1] if k > 0 else None
            right = centers[k + 1] if k < len(centers) - 1 else None
            wk = np.zeros(n_px)
            if left is None:
                wk[idx <= c] = 1.0
            else:
                m = (idx >= left) & (idx <= c)
                wk[m] = (idx[m] - left) / (c - left)
            if right is None:
                wk[idx >= c] = 1.0
            else:
                m = (idx >= c) & (idx <= right)
                wk[m] = (right - idx[m]) / (right - c)
            wts.append(wk)
        return wts
    wy, wx = hats(h, cy), hats(w, cx)
    for i in range(ty):
        rows = np.nonzero(wy[i])[0]
        for j in range(tx):
            cols = np.nonzero(wx[j])[0]
            r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
            psf = _psf_at(table, ch, xs[int(cy[i]), int(cx[j])], ys[int(cy[i]), int(cx[j])])
            m = psf.shape[0] // 2
            # convolve a margin-padded window, keep the support of this tile's weights
            R0, R1 = max(r0 - m, 0), min(r1 + m, h)
            C0, C1 = max(c0 - m, 0), min(c1 + m, w)
            sub = np.pad(channel[R0:R1, C0:C1], ((m, m), (m, m)), mode="edge")
            conv = fftconvolve(sub, psf, mode="same")[m:-m, m:-m]
            conv = conv[r0 - R0:r0 - R0 + (r1 - r0), c0 - C0:c0 - C0 + (c1 - c0)]
            out[r0:r1, c0:c1] += np.outer(wy[i][r0:r1], wx[j][c0:c1]) * conv
    return out


def _sensor_coords(cfg, shape, pixel_mm, center=(0.0, 0.0)):
    h, w = shape
    xs = (np.arange(w) - (w - 1) / 2) * pixel_mm + center[0]
    ys = ((h - 1) / 2 - np.arange(h)) * pixel_mm + center[1]
    return np.meshgrid(xs, ys)


def render(cfg, scene, width_px=864, table=None, tiles=(6, 8), progress=None):
    """Simulated full-sensor image (float RGB in [0, 1]) at width_px across
    the sensor. `scene` is an (H, W, 3) float array: the ideal image."""
    sw, sh = cfg.lens.sensor_mm
    pixel_mm = sw / width_px
    height_px = int(round(sh / pixel_mm))
    if table is None:
        table = psf_table(cfg, pixel_mm * 1e3, progress=progress)
    xs, ys = _sensor_coords(cfg, (height_px, width_px), pixel_mm)
    img = _remap(scene, cfg, xs, ys, (sw, sh))
    ri = _ri_map(cfg, xs, ys)
    out = np.stack([_blur(img[..., c], table, ch, xs, ys, tiles) for c, ch in enumerate("RGB")], axis=-1)
    return np.clip(out * ri[..., None], 0, 1), table


def render_crop(cfg, scene, center_mm, size_px=256, pixel_um=MFT_PIXEL_UM, table=None, tiles=(2, 2),
                progress=None):
    """Native-resolution patch of the simulated image centred at center_mm
    (sensor x, y). The scene is sampled at the matching ideal positions."""
    sw, sh = cfg.lens.sensor_mm
    pixel_mm = pixel_um * 1e-3
    if table is None:
        table = psf_table(cfg, pixel_um, progress=progress)
    xs, ys = _sensor_coords(cfg, (size_px, size_px), pixel_mm, center_mm)
    img = _remap(scene, cfg, xs, ys, (sw, sh))
    ri = _ri_map(cfg, xs, ys)
    out = np.stack([_blur(img[..., c], table, ch, xs, ys, tiles) for c, ch in enumerate("RGB")], axis=-1)
    return np.clip(out * ri[..., None], 0, 1), table


def ideal_crop(cfg, scene, center_mm, size_px=256, pixel_um=MFT_PIXEL_UM):
    """The same patch of the ideal (perfect, distortion-free) image."""
    sw, sh = cfg.lens.sensor_mm
    xs, ys = _sensor_coords(cfg, (size_px, size_px), pixel_um * 1e-3, center_mm)
    h_px, w_px = scene.shape[:2]
    col = (xs / sw + 0.5) * w_px - 0.5
    row = (0.5 - ys / sh) * h_px - 0.5
    return np.stack([map_coordinates(scene[..., c], [row, col], order=1, mode="nearest")
                     for c in range(3)], axis=-1)


# --- test chart -------------------------------------------------------------------

def test_chart(width=5184, height=3888, stars=(4, 5)):
    """Grid of Siemens stars (36 spokes) with 5-degree slanted-edge squares
    between them, on mid grey: a resolution and colour-fringing target at the
    sensor's native 20 MP size. Built patch by patch (no full-frame
    temporaries)."""
    img = np.full((height, width), 0.5, dtype=np.float32)
    ny, nx = stars
    cell_w, cell_h = width / nx, height / ny
    rad = 0.36 * min(cell_w, cell_h)
    R = int(math.ceil(rad))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    r = np.hypot(xx, yy)
    star = (0.5 + 0.45 * np.sign(np.sin(18 * np.arctan2(yy, xx)))).astype(np.float32)
    star_mask = r < rad
    half = 0.12 * cell_w
    S = int(math.ceil(half * 1.5))
    vy, vx = np.mgrid[-S:S + 1, -S:S + 1].astype(np.float32)
    a = math.radians(5)
    u = vx * math.cos(a) + vy * math.sin(a)
    v = -vx * math.sin(a) + vy * math.cos(a)
    square = (np.abs(u) < half) & (np.abs(v) < half)
    for i in range(ny):
        for j in range(nx):
            cx, cy = int(round((j + 0.5) * cell_w)), int(round((i + 0.5) * cell_h))
            win = img[cy - R:cy + R + 1, cx - R:cx + R + 1]
            win[star_mask] = star[star_mask]
            if j < nx - 1 and i < ny - 1:
                sx, sy = int(round((j + 1) * cell_w)), int(round((i + 1) * cell_h))
                win = img[sy - S:sy + S + 1, sx - S:sx + S + 1]
                win[square] = 0.08
    return np.repeat(img[..., None], 3, axis=2)
