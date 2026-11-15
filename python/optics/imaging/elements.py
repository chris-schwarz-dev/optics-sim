"""What each element of a camera lens does.

For a configured lens this module reports, per element:

* shape (biconvex, meniscus convex toward the object, ...), focal length in
  air and its share of the lens's refracting power,
* the glass type and what such a glass is used for,
* aspheric surfaces and which aberration their aspheric departure acts on,
* its third-order (Seidel) contributions, for the singlet or cemented
  component it belongs to, and whether it adds to or cancels what the rest
  of the lens produces,
* whether it sits near the stop (acts on aperture aberrations) or far from
  it (acts on field aberrations: distortion, lateral colour, astigmatism),

and per group: its focal length, its role (written by hand in the lens file
under "groups"; otherwise groups are the runs of elements between variable
gaps), and how far it moves when zooming and focusing.

Power share: with the marginal ray entering at height y1, the system power
is exactly sum_j y_j phi_j / y1 over all surfaces (ynu trace). A cemented
interface phi = (n2 - n1) c is split between its two elements as
(n2 - 1) c and -(n1 - 1) c, i.e. as if a thin air gap separated them.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from .paraxial import ParaxialSystem, trace
from .prescription import LensState
from .seidel import NAMES, TERMS, seidel

ABERR_TERMS = ("SI", "SII", "SIII", "SIV", "SV", "CI", "CII")
UNITS = {t: "um" for t in ABERR_TERMS}
UNITS["SV"] = "%"


def term_value(sr, term, surfaces=None, asph_only=False):
    """Contribution in display units: transverse ray error at the sensor (um)
    for the full-aperture / full-field ray; distortion in % of the image height."""
    if asph_only:
        S = sr.S
        sr.S = sr.S_asph
        try:
            return term_value(sr, term, surfaces)
        finally:
            sr.S = S
    v = sr.transverse_um(term, surfaces)
    return v * 1e-3 / sr.image_height * 100 if term == "SV" else v


@dataclass
class Element:
    number: int                 # 1-based, front to back
    surfaces: tuple             # (front, back) surface indices
    nd: float
    vd: float
    glass_name: str
    glass_class: str
    shape: str
    focal_mm: float
    power_share: float          # fraction of the lens's power (marginal-ray weighted)
    aspheric: list              # surface indices with aspheric terms
    component: int              # index into the component list
    group: int = -1
    cemented_with: list = field(default_factory=list)
    is_cover: bool = False
    notes: list = field(default_factory=list)


@dataclass
class Component:
    elements: list              # element numbers
    surfaces: list              # all surface indices (front ... back)
    values: dict                # term -> contribution (um at the sensor; distortion in %)
    stop_ratio: float           # mean |chief height / marginal height|
    side: str                   # "front" / "rear" of the stop


@dataclass
class Group:
    name: str
    role: str
    elements: list
    surfaces: tuple
    focal_mm: float
    zoom_travel_mm: float = 0.0
    focus_travel_mm: float = 0.0


@dataclass
class Description:
    elements: list
    components: list
    groups: list
    totals: dict                # term -> whole-lens value (same units)
    seidel: object


def glass_class(nd, vd, name=""):
    """(short class, what it is used for)."""
    name = (name or "").lower()
    if "cover" in name or "filter" in name:
        return "filter / cover plate", ""
    if vd >= 75:
        return ("ED (extra-low dispersion)",
                "very low dispersion with anomalous partial dispersion: reduces the secondary spectrum, the "
                "colour fringing that an ordinary crown-flint pair leaves behind")
    if vd >= 62:
        return ("low-dispersion crown", "low dispersion keeps the colour error of a positive element small")
    if vd >= 45 and nd >= 1.65:
        return ("lanthanum crown (high index, low dispersion)",
                "high index gives the needed power with gentler curves, so less spherical aberration and a "
                "smaller Petzval (field-curvature) contribution, at moderate dispersion")
    if vd >= 50:
        return "crown", "an ordinary low-dispersion glass"
    if vd < 35:
        return ("dense flint (high dispersion)",
                "strong dispersion: paired against crowns of opposite power it cancels their colour error")
    return "barium flint / medium glass", "intermediate index and dispersion"


def _shape(c1, c2, f):
    sign = "positive" if f > 0 else "negative"
    if c1 == 0 and c2 == 0:
        return "plane-parallel plate"
    if c1 == 0:
        kind = "plano-convex" if c2 < 0 else "plano-concave"
    elif c2 == 0:
        kind = "convex-plano" if c1 > 0 else "concave-plano"
    elif c1 > 0 > c2:
        kind = "biconvex"
    elif c1 < 0 < c2:
        kind = "biconcave"
    elif c1 > 0:
        kind = "meniscus, convex toward the object"
    else:
        kind = "meniscus, concave toward the object"
    return f"{sign} {kind}"


def _thick_focal(n, c1, c2, t):
    phi = (n - 1) * (c1 - c2) + (n - 1) ** 2 * t * c1 * c2 / n
    return math.inf if phi == 0 else 1.0 / phi


def _group_focal(ps, i0, i1):
    """Focal length (in air) of surfaces i0..i1."""
    sub = ParaxialSystem(c=ps.c[i0:i1 + 1], t=np.append(ps.t[i0:i1], 0.0), n=ps.n[i0:i1 + 1], n0=1.0)
    _, nu = trace(sub, 1.0, 0.0)
    return math.inf if abs(nu[-1]) < 1e-12 else -1.0 / nu[-1]


def _default_groups(lens):
    """Runs of glass between variable gaps (and the stop as a separator)."""
    groups, start = [], 0
    for i, s in enumerate(lens.surfaces):
        if isinstance(s.thickness, str) or i == len(lens.surfaces) - 1:
            groups.append((start, i))
            start = i + 1
    return [dict(name=f"G{k + 1}", surfaces=list(g), role="") for k, g in enumerate(groups)]


def _group_positions(lens, state, groups):
    cfg = lens.configure(state)
    return [cfg.vertices[g["surfaces"][0]] - cfg.sensor_z for g in groups]


def describe(cfg) -> Description:
    lens = cfg.lens
    sr = seidel(cfg)
    ps = cfg.paraxial
    surfs = lens.surfaces
    M = len(surfs)
    y = sr.y
    # power share per surface, cemented interfaces split between neighbours
    n_before = [ps.index_before(j) for j in range(M)]
    total_power = float(np.sum(y * (np.array(ps.n) - np.array(n_before)) * ps.c))

    # --- elements and components
    elements, components = [], []
    j = 0
    while j < M:
        if surfs[j].glass is None:
            j += 1
            continue
        first = j
        nums = []
        while j < M and surfs[j].glass is not None:
            spec = surfs[j]
            g = spec.glass
            nd = g.index_at(0.5875618)
            c1, c2 = surfs[j].curvature, surfs[j + 1].curvature
            t = cfg.paraxial.t[j]
            f = _thick_focal(nd, c1, c2, t)
            n_p = ps.n[j]                  # same index as the trace, so the shares sum exactly
            share = (y[j] * (n_p - 1) * c1 - y[j + 1] * (n_p - 1) * c2) / total_power if total_power else 0.0
            name = getattr(g, "name", "") or ""
            cls, _ = glass_class(g.nd, g.vd, name)
            asph = [k for k in (j, j + 1) if surfs[k].is_aspheric]
            el = Element(number=len(elements) + 1, surfaces=(j, j + 1), nd=g.nd, vd=g.vd, glass_name=name,
                         glass_class=cls, shape=_shape(c1, c2, f), focal_mm=f, power_share=share,
                         aspheric=asph, component=len(components),
                         is_cover=("cover" in name.lower() or "filter" in name.lower()))
            elements.append(el)
            nums.append(el.number)
            j += 1
        last = j                       # back surface of the component (air after)
        idx = list(range(first, last + 1))
        values = {t: term_value(sr, t, idx) for t in TERMS}
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = float(np.nanmean(np.abs(sr.ybar[idx]) / np.maximum(np.abs(y[idx]), 1e-9)))
        side = "front" if first < cfg.stop_index else "rear"
        components.append(Component(elements=nums, surfaces=idx, values=values, stop_ratio=ratio, side=side))
        for n_ in nums:
            elements[n_ - 1].cemented_with = [m for m in nums if m != n_]
    totals = {t: term_value(sr, t) for t in TERMS}

    # --- groups
    gspec = lens.spec.get("groups") or _default_groups(lens)
    zoom = getattr(cfg.state, "zoom", 0.0) if hasattr(cfg, "state") else 0.0
    def positions(state):
        try:
            return _group_positions(lens, state, gspec)
        except Exception:            # a state that cannot be configured: report no motion
            return None
    pos_w = positions(LensState(zoom=0.0)) if lens.is_zoom else None
    pos_t = positions(LensState(zoom=1.0)) if lens.is_zoom else None
    pos_inf = positions(LensState(zoom=zoom))
    pos_close = positions(LensState(zoom=zoom, object_distance=lens.min_focus(zoom)))
    groups = []
    for k, g in enumerate(gspec):
        i0, i1 = g["surfaces"]
        members = [e.number for e in elements if i0 <= e.surfaces[0] <= i1]
        if not members:
            continue
        gr = Group(name=g.get("name", f"G{k + 1}"), role=g.get("role", ""), elements=members,
                   surfaces=(i0, i1), focal_mm=_group_focal(ps, i0, i1))
        if pos_w is not None and pos_t is not None:
            gr.zoom_travel_mm = float(pos_t[k] - pos_w[k])
        if pos_inf is not None and pos_close is not None:
            gr.focus_travel_mm = float(pos_close[k] - pos_inf[k])
        for m in members:
            elements[m - 1].group = len(groups)
        groups.append(gr)

    desc = Description(elements=elements, components=components, groups=groups, totals=totals, seidel=sr)
    for el in elements:
        el.notes = _notes(el, desc, cfg)
    return desc


def _fmt_f(f):
    return "flat (no power)" if not math.isfinite(f) or abs(f) > 1e5 else f"f = {f:+.1f} mm"


def _notes(el, desc, cfg):
    if el.is_cover:
        return ["Flat plate standing for the sensor's cover glass and filter stack (IR cut, anti-aliasing). "
                "It is not a lens, but the design has to include it: a thick plate in the converging beam "
                "adds spherical aberration and moves the focus back."]
    notes = []
    share = el.power_share
    notes.append(f"{el.shape[0].upper() + el.shape[1:]} lens, {_fmt_f(el.focal_mm)} in air; carries "
                 f"{share:+.0%} of the lens's refracting power (weighted by marginal-ray height).")
    cls, use = glass_class(el.nd, el.vd, el.glass_name)
    gl = f"Glass: {cls}, nd {el.nd:.3f}, vd {el.vd:.1f}"
    if "mold" in el.glass_name.lower():
        gl += " (low softening point: suited to precision-moulded aspheres)"
    notes.append(gl + (f" - {use}." if use else "."))
    if el.cemented_with:
        others = ", ".join(f"E{m}" for m in el.cemented_with)
        notes.append(f"Cemented to {others}: the pair acts as one component. Cementing removes two glass-air "
                     f"surfaces (less flare) and the buried interface, between glasses of different "
                     f"dispersion, corrects colour with little effect on the other aberrations.")
    comp = desc.components[el.component]
    if comp.stop_ratio < 0.5:
        notes.append("Close to the aperture stop (chief ray low, marginal ray high): it acts mainly on the "
                     "aperture aberrations - spherical aberration and axial colour - and hardly on distortion.")
    elif comp.stop_ratio > 1.5:
        notes.append(f"Far from the stop on its {comp.side} side (chief ray higher than the marginal ray): it "
                     f"acts strongly on the field aberrations - distortion, lateral colour, astigmatism.")
    # Seidel roles of the component
    notes.append(_seidel_sentence(comp, desc))
    # aspheric surfaces
    if el.aspheric:
        sr = desc.seidel
        idx = list(el.aspheric)
        vals = {t: term_value(sr, t, idx, asph_only=True) for t in ("SI", "SII", "SIII", "SV")}
        scale = {t: max(abs(c.values[t]) for c in desc.components) or 1.0 for t in vals}
        top = sorted(vals, key=lambda t: -abs(vals[t]) / scale[t])[:2]
        parts = []
        for t in top:
            without = desc.totals[t] - vals[t]
            verb = "correcting" if vals[t] * without < 0 else "adding to"
            parts.append(f"{verb} {NAMES[t]} ({_val(t, vals[t])})")
        faces = " and ".join(f"S{k + 1}" for k in idx)
        notes.append(f"Aspheric surface{'s' if len(idx) > 1 else ''} {faces}: the departure from a sphere acts "
                     f"mostly by " + " and ".join(parts) + ".")
    gi = el.group
    if gi >= 0:
        g = desc.groups[gi]
        mv = []
        if abs(g.zoom_travel_mm) > 0.05:
            mv.append(f"moves {abs(g.zoom_travel_mm):.1f} mm {'forward' if g.zoom_travel_mm < 0 else 'back'} "
                      f"from wide to tele")
        if abs(g.focus_travel_mm) > 0.02:
            mv.append(f"moves {abs(g.focus_travel_mm):.2f} mm "
                      f"{'forward' if g.focus_travel_mm < 0 else 'back'} to focus at the closest distance")
        notes.append(f"Part of {g.name}" + (f" ({'; '.join(mv)})" if mv else "") + ".")
    return notes


def _val(t, v):
    return f"{v:+.2f} %" if t == "SV" else f"{v:+.0f} um" if abs(v) >= 10 else f"{v:+.1f} um"


def _seidel_sentence(comp, desc):
    """Largest third-order contributions of a component. Terms are ranked
    relative to the largest single-component contribution to the same term,
    so that a term which is big in absolute size for every element (say,
    distortion in a 9 mm lens) does not crowd out the others."""
    scores = {}
    for t in ABERR_TERMS:
        mx = max(abs(c.values[t]) for c in desc.components) or 1.0
        scores[t] = abs(comp.values[t]) / mx
    ranked = sorted(scores, key=lambda t: -scores[t])
    top = [t for t in ranked if scores[t] > 0.35][:3] or ranked[:2]
    minor = scores[top[0]] <= 0.35
    who = "This cemented component" if len(comp.elements) > 1 else "This element"
    parts = []
    for t in top:
        own = comp.values[t]
        rest = desc.totals[t] - own
        if own * rest < 0 and abs(rest) > 1e-12:
            if abs(own) <= abs(rest):
                parts.append(f"{NAMES[t]} {_val(t, own)}, cancelling {abs(own) / abs(rest):.0%} of the "
                             f"{_val(t, rest)} from the rest of the lens")
            else:
                parts.append(f"{NAMES[t]} {_val(t, own)}: a main source of it, the rest of the lens cancels "
                             f"{abs(rest) / abs(own):.0%} ({_val(t, rest)})")
        else:
            parts.append(f"{NAMES[t]} {_val(t, own)}, adding to the rest of the lens ({_val(t, rest)})")
    head = (f"{who} makes no large third-order contribution; it fine-tunes the balance. Largest: "
            if minor else f"{who}'s main third-order (Seidel) contributions: ")
    return head + "; ".join(parts) + "."
