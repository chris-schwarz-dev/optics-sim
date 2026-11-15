"""Field-dependent analyses of a configured camera lens (LensConfig).

Everything is evaluated on the fixed sensor plane of the configured state
(zoom position, focus distance, F-number), so focus errors, focus breathing,
field curvature and vignetting of that state all appear as they would in a
photo. Fields are image heights on the sensor (mm from the centre, along +y);
`rel` fields are fractions of the half-diagonal.

* spot_diagram, ray_fans: real aimed rays; offsets relative to the d-line
  chief ray (so lateral colour shows as a shift of the F / C spots).
* field_curves: tangential / sagittal focus per field, from pairs of rays a
  small step either side of the chief ray in the tangential (y) and
  sagittal (x) section -- the real-ray counterpart of Coddington's
  equations -- as axial distances from the sensor.
* distortion: real chief-ray height against the ideal (f tan(theta) for an
  object at infinity, m * object height for a finite object).
* lateral_colour: chief-ray height at each wavelength minus the d-line one.
* longitudinal_colour: paraxial focus shift against wavelength.
* relative_illumination: sensor irradiance from a uniform Lambertian object
  is L times the projected solid angle of the cone of light arriving at the
  sensor point P, i.e. the cone's area in direction-cosine (L, M) space
  (Welford, "Aberrations of Optical Systems", sec. 4.6). The cone runs from
  the exit pupil to P: for a grid of aimed rays, each ray's crossing of the
  paraxial exit-pupil plane is joined to the chief ray's sensor point, so
  cos^4 fall-off, pupil aberration and mechanical vignetting (clipped rays
  drop out) are included. (Using the rays' own directions instead would be
  wrong wherever the field is curved: they converge on an image point off
  the sensor.) Checked against a Monte Carlo irradiance count and cos^4 in
  tests/test_imaging.py.
* wavefront / psf: wavefront.compute_wavefront's reference-sphere OPD with the
  reference point on the sensor (image_plane_z); polychromatic PSFs are the
  weighted sum of per-wavelength PSFs, each resampled from its own
  (e1, e2) plane onto the sensor plane around the d-line chief ray, so
  lateral colour and the obliquity of the chief ray are kept.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from ..diffraction import mtf_from_psf, mtf_frequencies, psf_from_wavefront
from ..materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM, FRAUNHOFER_G_UM
from ..wavefront import _compute
from .paraxial import image_distance
from .rays import Field, field_for_height, launch, pupil_grid, pupil_polar, sensor_hits

# CIE 1931 photopic luminosity V(lambda) at 50 nm steps: a visual-band weighting
PHOTOPIC = ((0.45, 0.038), (0.50, 0.323), (0.55, 0.995), (0.60, 0.631), (0.65, 0.107))
# Approximate colour-camera channel responses (sensor x Bayer filter x IR cut),
# coarse 3-4 point stand-ins for a typical CMOS sensor; enough to give each
# channel its own chromatic blur in image simulation.
RGB_BANDS = {
    "R": ((0.59, 0.5), (0.62, 1.0), (0.65, 0.7)),
    "G": ((0.50, 0.5), (0.53, 1.0), (0.56, 0.9), (0.59, 0.3)),
    "B": ((0.43, 0.6), (0.46, 1.0), (0.49, 0.6)),
}
LINES = {"g": FRAUNHOFER_G_UM, "F": FRAUNHOFER_F_UM, "d": FRAUNHOFER_D_UM, "C": FRAUNHOFER_C_UM}


def field_heights(cfg, rel_fields):
    return [float(r) * cfg.lens.max_image_height for r in rel_fields]


class FieldCache:
    """Per-configuration cache of fields (secant solves) and aimed rays."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._fields = {}
        self._launch = {}

    def field(self, h):
        key = round(h, 6)
        if key not in self._fields:
            self._fields[key] = field_for_height(self.cfg, h)
        return self._fields[key]

    def rays(self, h, pupil, tag):
        key = (round(h, 6), tag)
        if key not in self._launch:
            self._launch[key] = launch(self.cfg, self.field(h), pupil)
        return self._launch[key]


def _cache(cfg):
    if not hasattr(cfg, "_field_cache"):
        cfg._field_cache = FieldCache(cfg)
    return cfg._field_cache


# --- geometric ---------------------------------------------------------------

@dataclass
class Spot:
    image_height: float
    xy: dict                # wavelength -> (N, 2) offsets from the d chief ray (mm); lost rays dropped
    chief: np.ndarray       # d-line chief ray on the sensor (x, y) mm
    rms_um: float           # polychromatic RMS radius about the centroid
    valid_fraction: float


def spot_diagram(cfg, rel_fields=(0.0, 0.5, 0.7, 1.0), wavelengths=(FRAUNHOFER_F_UM, FRAUNHOFER_D_UM,
                                                                     FRAUNHOFER_C_UM),
                 n_rings=8, n_arms=24):
    fc = _cache(cfg)
    pupil = pupil_polar(n_rings, n_arms)
    out = []
    for h in field_heights(cfg, rel_fields):
        o, d = fc.rays(h, pupil, ("polar", n_rings, n_arms))
        xy_d, _ = sensor_hits(cfg, o, d, FRAUNHOFER_D_UM)
        chief = xy_d[0].copy()
        spots, allpts, nvalid = {}, [], 0
        for wl in wavelengths:
            xy, res = sensor_hits(cfg, o, d, wl)
            ok = res.valid
            spots[wl] = xy[ok] - chief
            allpts.append(spots[wl])
            nvalid += ok.sum()
        pts = np.vstack(allpts)
        rms = float(np.sqrt(np.mean(np.sum((pts - pts.mean(0)) ** 2, axis=1)))) * 1e3 if len(pts) else np.nan
        out.append(Spot(h, spots, chief, rms, nvalid / (len(o) * len(wavelengths))))
    return out


def ray_fans(cfg, image_height, wavelengths=(FRAUNHOFER_F_UM, FRAUNHOFER_D_UM, FRAUNHOFER_C_UM), n=41):
    """Transverse ray aberration (um) against normalized pupil coordinate:
    tangential fan (py, ey) and sagittal fan (px, ex), relative to the d chief."""
    fc = _cache(cfg)
    p = np.linspace(-1, 1, n) * 0.999
    tan_pupil = np.column_stack([np.zeros(n), p])
    sag_pupil = np.column_stack([p, np.zeros(n)])
    o_c, d_c = fc.rays(image_height, np.zeros((1, 2)), "chief")
    chief, _ = sensor_hits(cfg, o_c, d_c, FRAUNHOFER_D_UM)
    chief = chief[0]
    o_t, d_t = fc.rays(image_height, tan_pupil, ("tfan", n))
    o_s, d_s = fc.rays(image_height, sag_pupil, ("sfan", n))
    out = {"pupil": p, "tangential": {}, "sagittal": {}}
    for wl in wavelengths:
        xy_t, _ = sensor_hits(cfg, o_t, d_t, wl)
        xy_s, _ = sensor_hits(cfg, o_s, d_s, wl)
        out["tangential"][wl] = (xy_t[:, 1] - chief[1]) * 1e3
        out["sagittal"][wl] = (xy_s[:, 0] - chief[0]) * 1e3
    return out


def _pair_focus(p1, d1, p2, d2, axis):
    """Axial (z) position where two rays' coordinates along `axis` coincide."""
    a1, a2 = d1[axis] / d1[2], d2[axis] / d2[2]
    if abs(a1 - a2) < 1e-15:
        return np.nan
    # coordinate along axis at z: p[axis] + (z - p[2]) * a
    return (p2[axis] - p1[axis] + p1[2] * a1 - p2[2] * a2) / (a1 - a2)


def field_curves(cfg, rel_fields=None, wavelength=FRAUNHOFER_D_UM, eps=0.05):
    """Tangential and sagittal focus (mm, + = behind the sensor) per field."""
    rel_fields = np.linspace(0, 1, 11) if rel_fields is None else rel_fields
    fc = _cache(cfg)
    pupil = np.array([[0.0, -eps], [0.0, eps], [-eps, 0.0], [eps, 0.0]])
    zt, zs = [], []
    for h in field_heights(cfg, rel_fields):
        o, d = fc.rays(h, pupil, ("cross", eps))
        _, res = sensor_hits(cfg, o, d, wavelength)
        if not res.valid.all():
            zt.append(np.nan)
            zs.append(np.nan)
            continue
        P, D = res.final_point, res.final_dir
        zt.append(_pair_focus(P[0], D[0], P[1], D[1], 1) - cfg.sensor_z)
        zs.append(_pair_focus(P[2], D[2], P[3], D[3], 0) - cfg.sensor_z)
    hs = np.array(field_heights(cfg, rel_fields))
    return hs, np.array(zt), np.array(zs)


def _chief_samples(cfg, rel_fields, wavelengths):
    """Chief-ray sensor heights per wavelength for evenly spaced object
    fields up to the one reaching the corner (one secant solve)."""
    fmax = _cache(cfg).field(cfg.lens.max_image_height)
    out = []
    for r in rel_fields:
        if fmax.finite:
            f = Field(0.0, object_height=r * fmax.object_height, finite=True)
        else:
            f = Field(0.0, angle=math.atan(r * math.tan(fmax.angle)))
        o, d = launch(cfg, f, np.zeros((1, 2)))
        row = []
        for wl in wavelengths:
            xy, _ = sensor_hits(cfg, o, d, wl)
            row.append(xy[0, 1])
        out.append((f, row))
    return out


def distortion(cfg, n=21):
    """Returns (real image height mm, distortion %)."""
    rel = np.linspace(0, 1, n)[1:]
    samples = _chief_samples(cfg, rel, [FRAUNHOFER_D_UM])
    hs, dist = [0.0], [0.0]
    for f, (y,) in samples:
        ideal = (cfg.first.efl * math.tan(f.angle)) if not f.finite else cfg.first.magnification * f.object_height
        hs.append(y)
        dist.append(100.0 * (y - ideal) / ideal)
    return np.array(hs), np.array(dist)


def lateral_colour(cfg, n=11, wavelengths=(FRAUNHOFER_G_UM, FRAUNHOFER_F_UM, FRAUNHOFER_C_UM)):
    """Returns (image height mm, {wavelength: chief-ray offset from d, um})."""
    rel = np.linspace(0, 1, n)
    wls = [FRAUNHOFER_D_UM] + list(wavelengths)
    samples = _chief_samples(cfg, rel, wls)
    hs = np.array([row[0] for _, row in samples])
    out = {wl: np.array([(row[k + 1] - row[0]) * 1e3 for _, row in samples]) for k, wl in enumerate(wavelengths)}
    return hs, out


def longitudinal_colour(cfg, wavelengths=None):
    """Paraxial on-axis focus relative to the sensor (um) against wavelength."""
    wavelengths = np.linspace(0.43, 0.67, 25) if wavelengths is None else wavelengths
    s = cfg.object_distance_from_first
    out = []
    for wl in wavelengths:
        ps = cfg.paraxial_at(wl)
        out.append((image_distance(ps, s) - ps.t[-1]) * 1e3)
    return np.asarray(wavelengths), np.array(out)


def relative_illumination(cfg, rel_fields=None, n=25, wavelength=FRAUNHOFER_D_UM):
    """Relative illumination (1 = centre) and the unvignetted fraction of
    the stop grid, per field."""
    rel_fields = np.linspace(0, 1, 11) if rel_fields is None else rel_fields
    fc = _cache(cfg)
    c = np.linspace(-1, 1, n)
    gx, gy = np.meshgrid(c, c)
    pupil = 0.995 * np.column_stack([gx.ravel(), gy.ravel()])   # edge inset, as pupil_polar
    inside = (gx ** 2 + gy ** 2 <= 1.0).ravel()
    if n % 2 == 0:
        raise ValueError("n must be odd (the grid must contain the chief ray)")
    c_idx = (n * n) // 2                      # grid centre = chief ray
    z_xp = cfg.first.exit_pupil_z
    areas, fractions = [], []
    for h in field_heights(cfg, rel_fields):
        o, d = fc.rays(h, pupil, ("ri", n))
        xy, res = sensor_hits(cfg, o, d, wavelength)
        ok = (res.valid & inside).reshape(n, n)
        # directions from each ray's exit-pupil point to the chief ray's sensor
        # point P: the cone of light arriving at P. (Not the rays' own final
        # directions: with field curvature those converge on an image point off
        # the sensor, and the cone toward it has the wrong size.)
        P = np.array([xy[c_idx, 0], xy[c_idx, 1], cfg.sensor_z])
        fp, fd = res.final_point, res.final_dir
        if np.isfinite(z_xp) and abs(cfg.sensor_z - z_xp) > 1.0:
            t = (z_xp - fp[:, 2]) / fd[:, 2]
            X = fp + t[:, None] * fd
            v = P - X
            v /= np.linalg.norm(v, axis=1, keepdims=True)
        else:                                  # (near-)telecentric: rays' own directions
            v = fd
        L = v[:, 0].reshape(n, n)
        M = v[:, 1].reshape(n, n)
        # quad cells with all four corners valid; shoelace area in (L, M)
        q = ok[:-1, :-1] & ok[1:, :-1] & ok[1:, 1:] & ok[:-1, 1:]
        x = [L[:-1, :-1], L[1:, :-1], L[1:, 1:], L[:-1, 1:]]
        y = [M[:-1, :-1], M[1:, :-1], M[1:, 1:], M[:-1, 1:]]
        a = 0.5 * np.abs(sum(x[k] * y[(k + 1) % 4] - x[(k + 1) % 4] * y[k] for k in range(4)))
        areas.append(float(np.sum(np.where(q, a, 0.0))))
        fractions.append(ok.sum() / inside.sum())
    areas = np.array(areas)
    return np.array(field_heights(cfg, rel_fields)), areas / areas[0], np.array(fractions)


# --- wave optics ----------------------------------------------------------------

def wavefront(cfg, image_height, wavelength=FRAUNHOFER_D_UM, n_rings=24, n_arms=64, defocus_mm=0.0):
    """Wavefront of one field on the sensor plane (+ optional defocus)."""
    fc = _cache(cfg)
    a = cfg.stop_radius
    ring = np.array([[1e-3 * math.cos(t), 1e-3 * math.sin(t)]
                     for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)])
    samples = pupil_polar(n_rings, n_arms)[1:]
    pupil = np.vstack([[0.0, 0.0], ring, samples])
    o, d = fc.rays(image_height, pupil, ("wf", n_rings, n_arms))
    f = fc.field(image_height)
    wf = _compute(cfg.system, wavelength, d[0], samples * a, launch=(o, d),
                  image_plane_z=cfg.sensor_z + defocus_mm,
                  object_point=(o[0] if f.finite else None))
    _smooth_pupil_coords(wf, a)
    return wf


def _smooth_pupil_coords(wf, stop_radius):
    """Replace each ray's exit-pupil coordinates (xi, eta) by a quadratic
    least-squares fit against its stop coordinates. This keeps the pupil's
    shape -- oblique pupils are shifted, elliptical and slightly distorted --
    but cannot fold: badly aberrated rim rays (a fast wide-angle at full
    aperture) can otherwise cross over interior rays on the reference
    sphere, and the OPD interpolation in to_grid then turns to noise."""
    s = wf.entrance_xy / stop_radius
    x, y = s[:, 0], s[:, 1]
    basis = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    if len(x) < 12:
        return
    cx, *_ = np.linalg.lstsq(basis, wf.xi, rcond=None)
    ce, *_ = np.linalg.lstsq(basis, wf.eta, rcond=None)
    wf.xi = basis @ cx
    wf.eta = basis @ ce


def _psf_on_sensor(wf, chief_ref, out_n, out_pitch_mm, n=128, pad=4):
    """PSF of one wavefront resampled onto a sensor-plane grid centred on
    chief_ref (x, y), normalized to unit sum."""
    psf, pitch = psf_from_wavefront(wf, n=n, pad_factor=pad)
    m = psf.shape[0]
    c = (np.arange(out_n) - out_n // 2) * out_pitch_mm
    sx, sy = np.meshgrid(c, c)
    # sensor offsets relative to this wavelength's image point Q
    dq = wf.image_point[:2] - chief_ref
    px, py = sx - dq[0], sy - dq[1]
    pts3 = np.stack([px, py, np.zeros_like(px)], axis=-1)
    u1 = pts3 @ wf.e1
    u2 = pts3 @ wf.e2
    ix = u1 / pitch + m // 2
    iy = u2 / pitch + m // 2
    out = map_coordinates(psf, [iy, ix], order=1, mode="constant", cval=0.0)
    s = out.sum()
    return out / s if s > 0 else out


def default_psf_pitch_um(cfg):
    """PSF sampling that scales with the diffraction blur: lambda_d N_w / 4
    (4 samples per Airy-ish lambda N), so a 256-sample window spans
    64 lambda N -- wide enough that truncating the PSF tails does not bias
    the low-frequency MTF (tests/test_imaging.py checks against the closed
    form), at any F-number."""
    return FRAUNHOFER_D_UM * cfg.first.working_f_number / 4.0


def polychromatic_psf(cfg, image_height, band=PHOTOPIC, out_n=256, out_pitch_um=None, n=128, pad=4,
                      defocus_mm=0.0):
    """Weighted PSF on the sensor plane, centred on the d-line chief ray.
    Returns (psf[iy, ix] with y radial for a +y field, pitch_mm, info)."""
    if out_pitch_um is None:
        out_pitch_um = default_psf_pitch_um(cfg)
    wf_d = wavefront(cfg, image_height, FRAUNHOFER_D_UM, defocus_mm=defocus_mm)
    ref = wf_d.image_point[:2]
    total = np.zeros((out_n, out_n))
    wsum = 0.0
    rms = {}
    for wl, w in band:
        wf = wavefront(cfg, image_height, wl, defocus_mm=defocus_mm)
        total += w * _psf_on_sensor(wf, ref, out_n, out_pitch_um * 1e-3, n=n, pad=pad)
        wsum += w
        rms[wl] = wf.rms_waves()
    psf = total / wsum
    return psf, out_pitch_um * 1e-3, {"rms_waves": rms, "chief_xy": ref,
                                      "valid_fraction": len(wf_d.opd_waves) / wf_d.n_total}


def pixel_mtf(nu_cyc_mm, pixel_um):
    """MTF of a 100%-fill square pixel aperture: |sinc(nu p)|."""
    return np.abs(np.sinc(np.asarray(nu_cyc_mm) * pixel_um * 1e-3))


def mtf_curves(psf, pitch_mm, pixel_um=None):
    """(nu cyc/mm, sagittal MTF, tangential MTF) -- for a +y field the
    tangential (radial) direction is along y."""
    mtf = mtf_from_psf(psf)
    m = mtf.shape[0]
    nu = mtf_frequencies(pitch_mm, m)[m // 2:]
    sag = mtf[m // 2, m // 2:]
    tan = mtf[m // 2:, m // 2]
    if pixel_um:
        pm = pixel_mtf(nu, pixel_um)
        sag, tan = sag * pm, tan * pm
    return nu, sag, tan


def mtf_vs_field(cfg, freqs=(10, 20, 40), rel_fields=None, band=PHOTOPIC, pixel_um=None, **kw):
    """MTF at the given spatial frequencies across the field.
    Returns (heights, {freq: (sag array, tan array)})."""
    rel_fields = np.linspace(0, 1, 7) if rel_fields is None else rel_fields
    hs = field_heights(cfg, rel_fields)
    out = {f: ([], []) for f in freqs}
    for h in hs:
        psf, pitch, _ = polychromatic_psf(cfg, h, band=band, **kw)
        nu, sag, tan = mtf_curves(psf, pitch, pixel_um)
        for f in freqs:
            out[f][0].append(float(np.interp(f, nu, sag)))
            out[f][1].append(float(np.interp(f, nu, tan)))
    return np.array(hs), {f: (np.array(a), np.array(b)) for f, (a, b) in out.items()}


def through_focus_mtf(cfg, image_height, freq=40.0, defocus_um=None, band=PHOTOPIC, **kw):
    """MTF at one frequency against sensor defocus (um)."""
    defocus_um = np.linspace(-60, 60, 13) if defocus_um is None else np.asarray(defocus_um)
    sag, tan = [], []
    for dz in defocus_um:
        psf, pitch, _ = polychromatic_psf(cfg, image_height, band=band, defocus_mm=dz * 1e-3, **kw)
        nu, s, t = mtf_curves(psf, pitch)
        sag.append(float(np.interp(freq, nu, s)))
        tan.append(float(np.interp(freq, nu, t)))
    return defocus_um, np.array(sag), np.array(tan)


# --- first-order summary ----------------------------------------------------------

def summary(cfg) -> dict:
    """First-order numbers of the configured state, for display."""
    fo = cfg.first
    lens = cfg.lens
    fcorner = _cache(cfg).field(lens.max_image_height)
    if fcorner.finite:
        fov = None
    else:
        fov = 2 * math.degrees(fcorner.angle)
    out = {
        "EFL (mm)": fo.efl,
        "F-number (inf)": fo.f_number,
        "working F-number": fo.working_f_number,
        "entrance pupil dia (mm)": 2 * fo.entrance_pupil_radius,
        "entrance pupil z (mm)": fo.entrance_pupil_z,
        "exit pupil to sensor (mm)": cfg.sensor_z - fo.exit_pupil_z,
        "magnification": fo.magnification,
        "diagonal FOV (deg)": fov,
        "total track (mm)": cfg.sensor_z,
        "focus travel from inf (mm)": cfg.focus_delta - lens.solve_focus(cfg.state.zoom, None),
    }
    if fcorner.finite:
        # field of view in the object plane (breathing shows up here)
        out["object field diagonal (mm)"] = 2 * abs(fcorner.object_height)
        out["angle of view (deg)"] = 2 * math.degrees(math.atan(abs(fcorner.object_height) /
                                                                 (cfg.object_distance_from_first -
                                                                  fo.entrance_pupil_z)))
    return out
