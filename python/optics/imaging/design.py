"""Small multi-configuration lens optimizer (damped least squares on real
rays), used to build stand-in designs to a specification.

The design is a lens spec dict (the data/lenses JSON layout, see
prescription.py). `Variable`s point into that dict: surface curvatures
(optimized as c = 1/R, which is smooth through flat), thicknesses, zoom-gap
table entries and asphere coefficients. Every merit evaluation rebuilds the
`Lens`, configures each zoom position at infinity focus (the focus group is
solved onto the sensor, as in use) and traces:

* Image residuals: for each zoom position, relative field (fractions of the
  full sensor diagonal) and wavelength, the transverse ray errors on the
  sensor of a pupil sample set relative to the d-line chief ray -- so the
  merit contains every monochromatic aberration plus longitudinal and
  lateral colour. Rays are launched from the paraxial entrance pupil (no
  aiming) to keep the merit smooth and cheap; the analyses later aim them.
* Penalties (soft constraints): EFL at each zoom position; minimum centre /
  edge thickness of glass, minimum edge air clearance (edges at the traced
  clear aperture); overall length; chief-ray angle at the sensor
  (telecentricity, which digital sensors need); |distortion|.

scipy.optimize.least_squares (trust-region reflective, finite-difference
Jacobian) does the minimisation. This is the classical damped-least-squares
lens-design loop (Kidger, "Intermediate Optical Design", ch. 7), not a
global optimizer: the starting point matters, which is why the stand-in
scripts start from a paraxial group layout.
"""

import copy
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from ..materials import FRAUNHOFER_C_UM, FRAUNHOFER_D_UM, FRAUNHOFER_F_UM
from ..raytrace import collimated_origins, field_direction, trace_bundle
from .prescription import Lens, LensState

WLS = (FRAUNHOFER_F_UM, FRAUNHOFER_D_UM, FRAUNHOFER_C_UM)


@dataclass
class Variable:
    path: tuple            # e.g. ("surfaces", 3, "r") or ("zoom", "gaps", "D5", 1)
    lo: float = -np.inf
    hi: float = np.inf
    kind: str = "value"    # "curv": stored as R, optimized as 1/R ; "value"
    scale: float = 1.0     # optimizer works on value / scale

    def get(self, spec):
        node = spec
        for p in self.path[:-1]:
            node = node[p]
        v = node.get(self.path[-1], 0.0) if isinstance(node, dict) else node[self.path[-1]]
        if self.kind == "curv":
            if v is None or (isinstance(v, str)) or abs(v) > 1e12:
                return 0.0
            return 1.0 / v
        return float(v)

    def set(self, spec, x):
        node = spec
        for p in self.path[:-1]:
            node = node[p]
        if self.kind == "curv":
            x = (1.0 / x) if abs(x) > 1e-9 else "inf"
        node[self.path[-1]] = x


@dataclass
class Targets:
    efl: list                       # per zoom position
    rel_fields: tuple = (0.0, 0.3, 0.5, 0.65, 0.8, 0.9, 1.0)
    field_weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.7)
    wavelengths: tuple = WLS
    wl_weights: tuple = (0.6, 1.0, 0.6)
    pupil_rings: int = 3
    pupil_arms: int = 12
    min_glass_center: float = 0.8
    min_glass_edge: float = 0.6
    min_air_edge: float = 0.15
    max_length: float = None        # first vertex -> sensor, any zoom position
    max_cra_deg: float = 30.0       # chief-ray angle at the sensor
    max_distortion: float = 0.06    # |fractional| at the full field
    distortion_weight: float = 100.0  # penalty per unit excess (times constraint_weight)
    lost_ray_penalty: float = 100.0   # residual of a ray that fails (a cliff: keep it modest)
    focus_room: bool = False          # keep room for the focus group to reach the minimum focus distance
    efl_weight: float = 1.0e5        # 0.1% EFL error ~ 100 um of image error
    constraint_weight: float = 30.0
    image_scale_um: float = 1.0     # residuals in units of this (um)
    aperture_margin: float = 1.05   # clear aperture = margin * traced height
    field_scale: float = 1.0        # continuation: fraction of the full field
    fno_override: float = None      # continuation: design at a slower aperture
    min_gaps: dict = field(default_factory=dict)   # variable gap name -> minimum (after focus solve)
    aim_pupil: bool = True          # second-order aimed pupil model (see _pupil_maps)
    vignetting: dict = field(default_factory=dict)  # rel field -> pupil y factor (design vignetting)
    focus_states: tuple = ()        # (zoom index, distance mm from sensor or "min", weight): close focus
    const_sums: list = field(default_factory=list)  # tuples of gap names whose sum stays fixed over zoom


def _pupil(rings, arms):
    pts = [(0.0, 0.0)]
    for i in range(1, rings + 1):
        r = math.sqrt(i / rings) * 0.995
        for k in range(arms):
            a = 2 * math.pi * (k + 0.5) / arms
            pts.append((r * math.cos(a), r * math.sin(a)))
    return np.array(pts)


def _is_finite(field):
    return not np.isscalar(field)


def _launch(cfg, field, pupil, pmap=None):
    """Rays for normalized stop coordinates `pupil`. `field` is a field angle
    (object at infinity; the unknowns are the crossings of the first vertex
    plane) or an object point (3,) (finite object; the unknowns are the ray
    slopes dx/dz, dy/dz). Without `pmap` the rays aim at the paraxial
    entrance pupil; with a map from _pupil_maps they follow a second-order
    fit to real aimed rays (pupil coma / pupil spherical aberration of
    wide-angle and zoom lenses)."""
    pupil = np.asarray(pupil, float)
    fo = cfg.first
    if pmap is not None:
        p0, bx, by, ay, cx = pmap
        x, y = pupil[:, 0], pupil[:, 1]
        p = np.column_stack([p0[0] + bx * x, p0[1] + by * y + ay * y * y + cx * x * x])
    else:
        ep = pupil * cfg.stop_radius * fo.stop_to_ep_scale
        if not _is_finite(field):
            d = field_direction(field)
            p = ep + ((0.0 - fo.entrance_pupil_z) / d[2]) * d[:2]
        else:
            p = (ep - field[:2]) / (fo.entrance_pupil_z - field[2])
    return _rays_from_params(cfg, field, p)


def _rays_from_params(cfg, field, p):
    if not _is_finite(field):
        d = field_direction(field)
        return collimated_origins(cfg.system, p[:, 0], p[:, 1], d), np.tile(d, (len(p), 1))
    d = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
    return np.tile(field, (len(p), 1)), d / np.linalg.norm(d, axis=1, keepdims=True)


def _params_of(cfg, field, o, d):
    if not _is_finite(field):
        z0 = cfg.system.elements[0].surface.vertex_z
        t = (z0 - o[:, 2]) / d[:, 2]
        return o[:, :2] + t[:, None] * d[:, :2]
    return d[:, :2] / d[:, 2:3]


# reference rays at 70% of the stop radius: at the extreme field of a fast
# wide-angle the rim rays can be physically blocked (TIR, clipping), while the
# 70% zone still traces; the second-order map is extrapolated to the rim
_AIM_R = 0.7
_AIM_REFS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]) * _AIM_R


def _pupil_maps(cfg, fields, iterations=10, init=None, out_params=None):
    """Aim 4 reference rays per field (chief, +x, +-y at 70% of the stop
    radius) through the stop with a few vectorized Newton steps (all fields
    at once, from the paraxial pupil) and fit the per-field map
    p(x, y) = p0 + (bx x, by y + ay y^2 + cx x^2). Fields whose aiming fails
    get None (paraxial launch).

    init: optional per-field starting launch parameters (from an earlier,
    converged solve - a warm start that also keeps the result from switching
    between converged and failed under tiny design changes); out_params, if
    a list, receives the converged parameters per field (None if failed)."""
    from ..raytrace import OpticalSystem
    k = cfg.stop_index
    head = OpticalSystem(elements=cfg.system.elements[:k], initial_medium=cfg.system.initial_medium)
    z_stop = cfg.system.elements[k].surface.vertex_z
    p, targets, steps = [], [], []
    for i, f in enumerate(fields):
        if init is not None and init[i] is not None:
            p.append(np.array(init[i], float))
        else:
            o, d = _launch(cfg, f, _AIM_REFS)
            p.append(_params_of(cfg, f, o, d))
        targets.append(_AIM_REFS * cfg.stop_radius)
        steps.append(np.full(4, 1e-7 if _is_finite(f) else 1e-5))
    p, targets, steps = np.vstack(p), np.vstack(targets), np.concatenate(steps)

    def hit(params):
        org, dirs = [], []
        for i, f in enumerate(fields):
            o, d = _rays_from_params(cfg, f, params[4 * i:4 * i + 4])
            org.append(o)
            dirs.append(d)
        org, dirs = np.vstack(org), np.vstack(dirs)
        if k == 0:
            pt, dr, ok = org, dirs, np.ones(len(org), bool)
        else:
            b = trace_bundle(org, dirs, FRAUNHOFER_D_UM, head)
            pt, dr, ok = b.final_point, b.final_dir, b.valid
        t = (z_stop - pt[:, 2]) / dr[:, 2]
        return np.where(ok[:, None], pt[:, :2] + t[:, None] * dr[:, :2], np.nan)

    sx = np.column_stack([steps, np.zeros_like(steps)])
    sy = np.column_stack([np.zeros_like(steps), steps])
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(iterations):
            f0 = hit(p) - targets
            jx = (hit(p + sx) - targets - f0) / steps[:, None]
            jy = (hit(p + sy) - targets - f0) / steps[:, None]
            det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
            upd = np.column_stack([(f0[:, 0] * jy[:, 1] - jy[:, 0] * f0[:, 1]) / det,
                                   (jx[:, 0] * f0[:, 1] - f0[:, 0] * jx[:, 1]) / det])
            p = np.where(np.isfinite(upd), p - upd, p)
        resid = np.abs(hit(p) - targets).max(axis=1)
    maps = []
    for i in range(len(fields)):
        q = p[4 * i:4 * i + 4]
        if not np.all(resid[4 * i:4 * i + 4] < 1e-4):
            maps.append(None)
            if out_params is not None:
                out_params.append(None)
            continue
        if out_params is not None:
            out_params.append(q.copy())
        p0, pxp, pyp, pym = q
        r, r2 = _AIM_R, _AIM_R * _AIM_R
        maps.append((p0, (pxp[0] - p0[0]) / r, (pyp[1] - pym[1]) / (2 * r),
                     (pyp[1] + pym[1] - 2 * p0[1]) / (2 * r2), (pxp[1] - p0[1]) / r2))
    return maps


def vignetting_factor(table: dict, rel_field: float) -> float:
    """Design vignetting: the pupil's y extent is scaled by this factor at a
    relative field (linear between table entries, 1 on axis). The clear
    apertures are later sized from the same reduced pupil, so the lens
    really clips the rim of oblique beams -- as real fast lenses do."""
    if not table:
        return 1.0
    keys = [0.0] + sorted(float(k) for k in table)
    vals = [1.0] + [float(table[k] if k in table else table[str(k)]) for k in sorted(table, key=float)]
    return float(np.interp(rel_field, keys, vals))


class Problem:
    def __init__(self, spec: dict, variables: list, targets: Targets, zoom_params=None):
        self.spec = copy.deepcopy(spec)
        self.vars = variables
        self.t = targets
        lens = Lens(self.spec)
        n = len(lens.positions_efl)
        self.zooms = zoom_params if zoom_params is not None else \
            ([0.0] if n == 1 else [lens.zoom_for_efl(f) for f in lens.positions_efl])
        self.pupil = _pupil(targets.pupil_rings, targets.pupil_arms)
        self.half_diag = lens.max_image_height
        self.last_heights = None
        self.last_lost = None
        self._map_cache = {}
        self._aim_init = {}
        self.history = []

    # -- vector <-> spec ------------------------------------------------------
    def x0(self):
        return np.array([v.get(self.spec) / v.scale for v in self.vars])

    def bounds(self):
        lo = np.array([v.lo / v.scale for v in self.vars])
        hi = np.array([v.hi / v.scale for v in self.vars])
        return lo, hi

    def apply(self, x, spec=None):
        spec = spec if spec is not None else self.spec
        for v, xi in zip(self.vars, x):
            v.set(spec, float(xi) * v.scale)
        return spec

    # -- merit ----------------------------------------------------------------
    def _chief_height(self, cfg, field):
        o, d = _launch(cfg, field, np.zeros((1, 2)))
        b = trace_bundle(o, d, FRAUNHOFER_D_UM, cfg.system)
        if not b.valid[0]:
            return np.nan
        return float(b.final_point[0, 1] + (cfg.sensor_z - b.final_point[0, 2]) / b.final_dir[0, 2]
                     * b.final_dir[0, 1])

    def _config_residuals(self, cfg, res, heights, weight=1.0, infinite=True, key=0):
        """Image residuals of one configuration (all fields, wavelengths).
        Fields reach the true sensor corner: one secant step on the real chief
        ray from the paraxial field. Returns (heights, distortion or None)."""
        t = self.t
        h_target = t.field_scale * self.half_diag
        efl = cfg.first.efl
        if infinite:
            v_p = h_target / efl                               # tan(field angle)
            make = lambda v: math.atan(v)
        else:
            s_obj = cfg.object_distance_from_first
            v_p = h_target / cfg.first.magnification           # object height (< 0 for m < 0)
            make = lambda v: np.array([0.0, v, -s_obj])
        h1 = self._chief_height(cfg, make(v_p))
        v_max = v_p * min(max(h_target / h1, 0.7), 1.4) if (np.isfinite(h1) and h1 > 0) else v_p
        fields = [make(rf * v_max) for rf in t.rel_fields]
        maps = _pupil_maps(cfg, fields) if t.aim_pupil else [None] * len(fields)
        dist = None
        for fi, (rf, fw) in enumerate(zip(t.rel_fields, t.field_weights)):
            fw = fw * weight
            pupil = self.pupil * [1.0, vignetting_factor(t.vignetting, rf)]
            o, d = _launch(cfg, fields[fi], pupil, maps[fi])
            traced = []
            for wl in t.wavelengths:
                b = trace_bundle(o, d, wl, cfg.system)
                tt = (cfg.sensor_z - b.final_point[:, 2]) / b.final_dir[:, 2]
                xy = b.final_point[:, :2] + tt[:, None] * b.final_dir[:, :2]
                traced.append((wl, b, xy))
                # clear apertures from the rays that reach the image only (a
                # ray that later fails may have wandered anywhere)
                if b.valid.any():
                    pts = b.points[1:, b.valid, :2]
                    heights = np.fmax(heights, np.hypot(pts[..., 0], pts[..., 1]).max(axis=1))
            chief = None
            for wl, b, xy in traced:
                if wl == FRAUNHOFER_D_UM and b.valid.any():
                    # the chief ray, or if it is lost the surviving ray nearest
                    # the pupil centre (no cliff in the CRA/distortion terms)
                    k = 0 if b.valid[0] else int(np.argmin(np.where(b.valid, np.hypot(*pupil.T), np.inf)))
                    chief, cdir = xy[k].copy(), b.final_dir[k]
            ref = chief
            if ref is None:
                ok = np.concatenate([xy[b.valid] for _, b, xy in traced])
                ref = ok.mean(axis=0) if len(ok) else np.zeros(2)
            for (wl, b, xy), ww in zip(traced, t.wl_weights):
                err = np.nan_to_num((xy - ref) * 1e3 / t.image_scale_um * fw * ww)
                err[~b.valid] = t.lost_ray_penalty * fw
                off = sum(np.size(r) for r in res)
                self._lost_idx.append(off + np.flatnonzero(np.repeat(~b.valid, 2)))
                res.append(err.ravel())
            # fixed number of residuals per field (least_squares needs it)
            if rf > 0:
                if chief is None:
                    res.append(t.constraint_weight * 10.0)
                else:
                    cra = math.degrees(math.acos(min(1.0, abs(cdir[2]))))
                    res.append(t.constraint_weight * max(0.0, cra - t.max_cra_deg) / 5.0)
            if infinite and rf == max(t.rel_fields) and rf > 0:
                if chief is None:
                    res.append(t.constraint_weight * 10.0)
                else:
                    dist = chief[1] / (efl * math.tan(fields[fi])) - 1.0
                    res.append(t.constraint_weight * max(0.0, abs(dist) - t.max_distortion) * t.distortion_weight)
        return heights, dist

    def _focus_room(self, lens, z, delta_inf):
        """Spacing left at the minimum focus distance, from a linear estimate
        of the focus travel (paraxial focus condition linearised about the
        infinity position): smooth, and defined even where an exact focus
        solve has no solution. One residual per min_gaps entry."""
        t = self.t
        obj = lens.min_focus(z)
        f0 = lens._focus_residual(z, delta_inf, obj, FRAUNHOFER_D_UM)
        h = 1e-3
        slope = (lens._focus_residual(z, delta_inf + h, obj, FRAUNHOFER_D_UM) - f0) / h
        if not np.isfinite(slope) or abs(slope) < 1e-9:
            return [t.constraint_weight * 10.0] * len(t.min_gaps)
        gaps = lens.gaps_at(z, delta_inf - f0 / slope)
        return [10 * t.constraint_weight * max(0.0, gmin - gaps[g]) for g, gmin in t.min_gaps.items()]

    def evaluate(self, x, detail=False):
        spec = self.apply(x, copy.deepcopy(self.spec))
        t = self.t
        try:
            lens = Lens(spec)
        except Exception:
            return None
        res = []
        self._lost_idx = []
        n_surf = len(lens.surfaces)
        heights = np.zeros(n_surf)
        lengths, info, all_gaps = [], [], []
        states = [(zi, None, 1.0) for zi in range(len(self.zooms))] + list(t.focus_states)
        for zi, dist_mm, weight in states:
            z = self.zooms[zi]
            try:
                obj = None
                if dist_mm is not None:
                    obj = lens.min_focus(z) if dist_mm == "min" else float(dist_mm)
                cfg = lens.configure(LensState(zoom=z, object_distance=obj, f_number=t.fno_override))
            except Exception:
                return None
            # the (modelled) entrance pupil defines the beam here; the stop
            # must not clip it (pupil aberration would turn into ray losses)
            cfg.system.elements[lens.stop_index].surface.semi_diameter = 1e3
            if dist_mm is None:
                res.append(t.efl_weight * (cfg.first.efl / t.efl[zi] - 1.0))
            if dist_mm is None and t.focus_room:
                res.extend(self._focus_room(lens, z, cfg.focus_delta))
            for gname, gmin in t.min_gaps.items():
                # strong: a focus group pushed against its neighbour makes the
                # surfaces overlap and rays drop out (no gradient there)
                res.append(10 * t.constraint_weight * max(0.0, gmin - cfg.gaps[gname]))
            lengths.append(cfg.sensor_z)
            all_gaps.append(cfg.gaps)
            heights, dist = self._config_residuals(cfg, res, heights, weight, infinite=dist_mm is None,
                                                   key=(zi, dist_mm))
            if dist is not None:
                info.append(dist)
        sd = heights * t.aperture_margin
        if getattr(self, "_frozen_sd", None) is not None:
            # inside a Jacobian: clearances at the base point's heights, so a
            # ray switching on or off does not make the edge constraints jump
            sd = self._frozen_sd.copy()
        sd[lens.stop_index] = 0.0
        self.last_heights = sd
        # thickness / clearance constraints at every configured state's gaps
        for gaps in all_gaps:
            th = lens.thicknesses(gaps)
            for i in range(n_surf - 1):
                s1, s2 = lens.surfaces[i], lens.surfaces[i + 1]
                if i == lens.stop_index:
                    h = sd[i + 1]
                elif i + 1 == lens.stop_index:
                    h = sd[i]
                else:
                    h = max(sd[i], sd[i + 1])
                h = max(h, 0.0)
                edge = th[i] + _sag(s2, h) - _sag(s1, h)
                # stiff: where the faces cross, rays fail abruptly (a cliff
                # the solver cannot see past), so keep well clear of it
                w = 10 * t.constraint_weight
                if s1.glass is not None:
                    res.append(w * max(0.0, t.min_glass_center - th[i]))
                    res.append(w * max(0.0, t.min_glass_edge - edge))
                else:
                    res.append(w * max(0.0, t.min_air_edge - edge))
                    res.append(w * max(0.0, 0.05 - th[i]))
        for names in t.const_sums:
            sums = [sum(lens.gaps_at(z)[g] for g in names) for z in self.zooms]
            res.extend(t.constraint_weight * 3 * (np.array(sums) - sums[0]))
        if t.max_length:
            for L in lengths:
                res.append(t.constraint_weight * max(0.0, L - t.max_length))
        out = np.concatenate([np.atleast_1d(np.asarray(r, float)) for r in res])
        self.last_lost = np.zeros(len(out), bool)          # residuals of rays that failed
        if self._lost_idx:
            self.last_lost[np.concatenate(self._lost_idx)] = True
        if detail:
            return out, dict(lengths=lengths, distortion=info, sd=sd)
        return out

    def _jac(self, x, r0=None):
        """Forward-difference Jacobian that ignores jumps. A ray crossing an
        aperture edge or the edge of validity switches its residual by a
        finite amount; divided by a 1e-6 step that is a 1e8-sized entry that
        swamps the scaling (x_scale="jac") and stalls the solver."""
        self._frozen_sd = None
        r0 = self._safe(x)
        lo, hi = self.bounds()
        J = np.empty((len(r0), len(x)))
        self._frozen_sd = None if self.last_heights is None else self.last_heights.copy()
        try:
            r0 = self._safe(x)                   # base point with the same frozen heights
            lost0 = self.last_lost.copy() if self.last_lost is not None and len(self.last_lost) == len(r0)                 else np.zeros(len(r0), bool)
            for i in range(len(x)):
                h = 1e-6 * max(1.0, abs(x[i]))
                if x[i] + h > hi[i]:
                    h = -h
                xp = x.copy()
                xp[i] += h
                self.last_lost = None
                dr = self._safe(xp) - r0
                lost1 = self.last_lost if self.last_lost is not None and len(self.last_lost) == len(r0)                     else np.ones(len(r0), bool)
                dr[lost0 | lost1] = 0.0          # a ray lost at either point has no slope
                dr[np.abs(dr) > 20.0] = 0.0      # any other discontinuity, not a slope
                J[:, i] = dr / h
        finally:
            self._frozen_sd = None
        return J

    def _safe(self, x):
        r = self.evaluate(x)
        if r is None or not np.all(np.isfinite(r)):
            n = self._n_res
            return np.full(n, 1e4)
        return r

    def run(self, max_nfev=200, verbose=0):
        x0 = self.x0()
        r0 = self.evaluate(x0)
        if r0 is None:
            raise ValueError("starting point does not evaluate")
        self._n_res = len(r0)
        lo, hi = self.bounds()
        x0 = np.clip(x0, lo + 1e-12, hi - 1e-12)
        sol = least_squares(self._safe, x0, jac=self._jac, bounds=(lo, hi), method="trf", x_scale="jac",
                            max_nfev=max_nfev, verbose=verbose)
        self.apply(sol.x)
        return sol

    def rms_um(self, x=None):
        """RMS of the image residuals only (um), for progress reports."""
        r = self.evaluate(self.x0() if x is None else x)
        return float(np.sqrt(np.mean(r ** 2)))


def _sag(s, h):
    """Sag of a SurfaceSpec at radial height h (base conic + asphere)."""
    c = s.curvature
    r2 = h * h
    arg = 1.0 - (1.0 + s.conic) * c * c * r2
    if arg < 0:
        return math.copysign(1.0 / abs(c) if c else 0.0, c) * 2.0   # beyond the hemisphere: flag
    z = c * r2 / (1.0 + math.sqrt(arg))
    for p, a in s.asphere.items():
        z += a * h ** p
    return z


def scale_spec(spec: dict, k: float) -> dict:
    """Scale every length of a design by k (radii, thicknesses, gaps,
    clear apertures; A_n -> A_n k^(1-n)). Angles and F-numbers unchanged."""
    spec = copy.deepcopy(spec)
    for row in spec["surfaces"]:
        if not isinstance(row.get("r"), str) and row.get("r") is not None:
            row["r"] = row["r"] * k
        if not isinstance(row["d"], str):
            row["d"] = row["d"] * k
        if row.get("sd"):
            row["sd"] = row["sd"] * k
        for key, val in (row.get("asph") or {}).items():
            if key.startswith("A"):
                row["asph"][key] = val * k ** (1 - int(key[1:]))
    z = spec["zoom"]
    z["gaps"] = {g: [v * k for v in vals] for g, vals in z["gaps"].items()}
    foc = spec.get("focus", {})
    if "close_gaps" in foc:
        foc["close_gaps"] = {g: [v * k for v in vals] for g, vals in foc["close_gaps"].items()}
    return spec


def set_clear_apertures(spec: dict, heights, stop_index: int):
    """Store traced clear apertures as the 'sd' of every non-stop surface."""
    for i, row in enumerate(spec["surfaces"]):
        if i != stop_index:
            row["sd"] = round(float(heights[i]), 3)
    return spec


# --- starting points ----------------------------------------------------------

def thin_system(powers, gaps):
    """ABCD of thin lenses in air: powers[k], gaps[k] between lens k and k+1.
    Returns (efl, bfl) -- bfl from the last lens."""
    m = np.eye(2)
    for k, phi in enumerate(powers):
        m = np.array([[1.0, 0.0], [-phi, 1.0]]) @ m
        if k < len(powers) - 1:
            m = np.array([[1.0, gaps[k]], [0.0, 1.0]]) @ m
    a, c = m[0, 0], m[1, 0]
    return -1.0 / c, -a / c


def element_curvatures(power, n, shape):
    """Thin-lens curvatures (c1, c2) of an element of the given power, index
    and Coddington shape factor X = (c1 + c2) / (c1 - c2)."""
    k = power / (n - 1.0)
    return k * (shape + 1.0) / 2.0, k * (shape - 1.0) / 2.0


def achromat_split(power, v_crown, v_flint):
    """Thin-lens achromat power split: phi_a = phi v_a / (v_a - v_b)."""
    return power * v_crown / (v_crown - v_flint), -power * v_flint / (v_crown - v_flint)


def group_surfaces(power, parts, gap_after, air=0.4):
    """Surfaces of one lens group from a thin-lens description.

    parts: list of elements; each is dict(g=glass dict, share=fraction of the
    group power, X=shape factor, t=centre thickness, cemented=True to cement
    it to the previous element (its first curvature is then taken from that
    element's second surface and the second recomputed for its power)).
    The group's last surface gets thickness `gap_after` (a number or a gap
    name). Thin-lens powers are a starting point only -- thickness and
    spacing shift them, and the optimizer takes it from there."""
    rows = []
    prev_c2 = None
    for k, p in enumerate(parts):
        g = p["g"]
        phi = power * p["share"]
        n = g["nd"]
        if p.get("cemented") and prev_c2 is not None:
            c1 = prev_c2
            c2 = c1 - phi / (n - 1.0)
            rows.pop()                             # drop the previous element's rear (air) surface
        else:
            c1, c2 = element_curvatures(phi, n, p.get("X", 0.0))
        front = {"r": (1.0 / c1) if abs(c1) > 1e-9 else "inf", "d": p.get("t", 2.0)}
        front.update(g)
        if p.get("asph_front"):
            front["asph"] = {"k": 0.0, "A4": 0.0, "A6": 0.0}
        rows.append(front)
        back = {"r": (1.0 / c2) if abs(c2) > 1e-9 else "inf", "d": air}
        if p.get("asph_back"):
            back["asph"] = {"k": 0.0, "A4": 0.0, "A6": 0.0}
        rows.append(back)
        prev_c2 = c2
    rows[-1]["d"] = gap_after
    return rows


def fit_back_focus(spec: dict, surface_index: int) -> dict:
    """Set the fixed thickness after `surface_index` (the air space in front
    of the cover glass) so that, averaged over the zoom positions, the lens
    is in focus at infinity with the focus group at its nominal position
    (delta = 0). Used on a fresh thick-lens starting point, whose back focus
    no longer matches the thin-lens layout, so the focus solve does not have
    to absorb the mismatch by moving the focus group somewhere unphysical."""
    from scipy.optimize import brentq
    spec = copy.deepcopy(spec)

    def mean_residual(d):
        spec["surfaces"][surface_index]["d"] = d
        lens = Lens(spec)
        zooms = [0.0] if not lens.is_zoom else [lens.zoom_for_efl(f) for f in lens.positions_efl]
        return float(np.mean([lens._focus_residual(z, 0.0, None, FRAUNHOFER_D_UM) for z in zooms]))

    d0 = float(spec["surfaces"][surface_index]["d"])
    lo, hi = 0.5, max(4 * d0, 80.0)
    if mean_residual(lo) * mean_residual(hi) > 0:
        raise ValueError("cannot place the image on the sensor by the back-focus gap alone")
    spec["surfaces"][surface_index]["d"] = brentq(mean_residual, lo, hi)
    return spec


def _group_paraxial(rows):
    """First-order data of a group of surface rows on its own (air in front
    and behind). Returns (efl, delta_front, delta_rear, length): principal
    planes relative to the group's first / last vertex."""
    from .paraxial import ParaxialSystem, first_order
    c, t, n = [], [], []
    for k, row in enumerate(rows):
        r = row.get("r")
        c.append(0.0 if (isinstance(r, str) or r is None or abs(r) > 1e12) else 1.0 / r)
        n.append(row["nd"] if "nd" in row else 1.0)
        t.append(0.0 if k == len(rows) - 1 else float(row["d"]))
    ps = ParaxialSystem(c=c, t=t, n=n)
    fo = first_order(ps, 1.0)
    length = sum(t)
    return fo.efl, fo.principal_front_z, fo.principal_rear_z - length, length


def thick_groups(groups, thin_focal_lengths, iterations=6):
    """Rescale each group's curvatures so its thick-lens EFL equals the
    thin-lens group focal length. Returns the principal-plane offsets
    [(delta_front, delta_rear)] per group, for converting thin-lens gaps
    (principal plane to principal plane) into vertex gaps:

        vertex gap (k -> k+1) = thin gap - delta_front[k+1] + delta_rear[k]
        last vertex -> image  = thin back focus + delta_rear[last]
    """
    offsets = []
    for rows, f_target in zip(groups, thin_focal_lengths):
        for _ in range(iterations):
            efl = _group_paraxial(rows)[0]
            s = efl / f_target            # power ~ curvature: scale curvatures by efl/f_target
            for row in rows:
                r = row.get("r")
                if not (isinstance(r, str) or r is None or abs(r) > 1e12):
                    row["r"] = r / s
        efl, df, dr, length = _group_paraxial(rows)
        if abs(f_target) > 200.0:
            # nearly afocal group: its principal planes lie far outside it and
            # carry no useful position information; centre it on the thin lens
            df, dr = length / 2.0, -length / 2.0
        offsets.append((df, dr))
    return offsets


def size_clear_apertures(spec: dict, rel_fields=(0.0, 0.3, 0.5, 0.65, 0.8, 0.9, 1.0), margin=1.03, extra_mm=0.2,
                         focus_points=2) -> dict:
    """Clear apertures from real aimed rays: every zoom position (tabulated
    plus mid-points), infinity and minimum focus, full aperture, real image
    heights up to the sensor corner, pupil edge in 16 directions. Each
    surface gets margin * max height + extra_mm (the stop keeps its
    F-number-driven radius). The pupil's y extent follows the spec's
    "design_vignetting" table, so oblique beams are clipped as designed."""
    from .rays import field_for_height, launch
    spec = copy.deepcopy(spec)
    for row in spec["surfaces"]:
        row.pop("sd", None)
    vig = spec.get("design_vignetting", {})
    lens = Lens(spec)
    lens.clear_apertures = None
    zooms = [0.0] if not lens.is_zoom else sorted(set(
        [lens.zoom_for_efl(f) for f in lens.positions_efl] + list(np.linspace(0, 1, 5))))
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    pupil = np.vstack([[0.0, 0.0], 0.995 * np.column_stack([np.cos(ang), np.sin(ang)])])
    heights = np.zeros(len(lens.surfaces))
    for z in zooms:
        dists = [None] + ([lens.min_focus(z)] if focus_points > 1 and lens.min_focus(z) > 0 else [])
        for dist in dists:
            cfg = lens.configure(LensState(zoom=z, object_distance=dist))
            for rf in rel_fields:
                f = field_for_height(cfg, rf * lens.max_image_height)
                o, d = launch(cfg, f, pupil * [1.0, vignetting_factor(vig, rf)])
                b = trace_bundle(o, d, FRAUNHOFER_D_UM, cfg.system)
                pts = b.points[1:, b.valid, :2]
                if pts.shape[1]:
                    heights = np.fmax(heights, np.max(np.hypot(pts[..., 0], pts[..., 1]), axis=1))
    for i, row in enumerate(spec["surfaces"]):
        if i != lens.stop_index:
            row["sd"] = round(float(heights[i] * margin + extra_mm), 3)
    return spec
