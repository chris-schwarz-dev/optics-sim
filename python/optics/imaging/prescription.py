"""Camera-lens prescriptions with variable gaps: zoom, focus and aperture.

A lens is stored as JSON in data/lenses/ in the layout lens patents use: a
table of surfaces (R, thickness d to the next surface, nd, vd, optional
theta_gF, optional semi-diameter, asphere data) where some thicknesses are
named variable gaps ("D5", "BF", ...), plus a table of those gaps at each
tabulated zoom position, at infinity focus and (optionally) at close focus.
See data/lenses/README.md for the schema.

A `LensState` (zoom position, object distance, F-number) is turned into a
concrete `LensConfig` (an `OpticalSystem`, the sensor plane, first-order
data):

* Zoom: each gap is interpolated (monotone PCHIP) as a function of
  u = log(nominal EFL) through the tabulated positions -- a zoom cam is a
  smooth curve, and log-EFL spaces the positions the way zoom lenses are
  usually tabulated (wide, geometric middle, tele).
* Focus: the focus movement is the difference between the close-focus and
  infinity gap tables (interpolated at the zoom position), scaled by a
  factor delta (delta = 1 is the tabulated close focus). delta is solved so
  the paraxial image falls exactly on the fixed sensor, for the requested
  object distance. The same solve at infinity removes the small image shift
  that interpolating gaps between tabulated positions would otherwise
  cause -- the role of the mechanical focus-tracking cam.
* Aperture: the stop radius is set so that the infinity F-number is the
  requested one; the tabulated maximum aperture (interpolated in u) caps it.

Object distance follows the camera convention: measured from the sensor
(the "minimum focus distance" in a lens spec sheet is measured that way).
"""

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from ..materials import ModelGlass, FRAUNHOFER_D_UM
from ..raytrace import OpticalSystem, SurfaceElement
from ..surfaces import EvenAsphereSurface, PlaneSurface, SphericalSurface
from .paraxial import ParaxialSystem, first_order, image_distance

LENS_DIR = os.environ.get("OPTICS_LENS_DIR") or os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "lenses"))

# Micro Four Thirds imaging area (Four Thirds standard): 17.3 x 13.0 mm.
MFT_SENSOR_MM = (17.3, 13.0)

_AUTO_SD = 1.0e3   # provisional semi-diameter while clear apertures are being sized


@dataclass
class SurfaceSpec:
    radius: float                 # mm; math.inf for a plane
    thickness: object             # float, or str naming a variable gap
    glass: object = None          # ModelGlass after the surface, None = air
    semi_diameter: float = None   # None = size automatically
    stop: bool = False
    conic: float = 0.0
    asphere: dict = field(default_factory=dict)   # power -> coefficient

    @property
    def curvature(self) -> float:
        return 0.0 if math.isinf(self.radius) else 1.0 / self.radius

    @property
    def is_aspheric(self) -> bool:
        return bool(self.asphere) or self.conic != 0.0


@dataclass
class LensState:
    zoom: float = 0.0              # 0 = wide end, 1 = tele end (log-EFL scale)
    object_distance: float = None  # mm from the sensor; None = infinity
    f_number: float = None         # None = wide open


@dataclass
class LensConfig:
    """A lens at one state: the traceable system plus its first-order data."""

    lens: "Lens"
    state: LensState
    system: OpticalSystem
    gaps: dict
    vertices: np.ndarray           # z of each surface vertex (first = 0)
    sensor_z: float
    stop_index: int
    stop_radius: float
    focus_delta: float
    max_f_number: float
    paraxial: ParaxialSystem       # at the d line
    first: object                  # paraxial.FirstOrder at the d line

    @property
    def efl(self) -> float:
        return self.first.efl

    @property
    def object_distance_from_first(self):
        if self.state.object_distance is None:
            return None
        return self.state.object_distance - self.sensor_z

    def paraxial_at(self, wavelength_um: float) -> ParaxialSystem:
        return self.lens._paraxial(self.gaps, wavelength_um, self.stop_index)


def _parse_radius(v):
    if v is None or (isinstance(v, str) and v.lower() in ("inf", "infinity", "flat")):
        return math.inf
    v = float(v)
    return math.inf if abs(v) > 1e12 else v


class Lens:
    """A lens design loaded from data/lenses/<id>.json."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.id = spec["id"]
        self.name = spec["name"]
        self.source = spec.get("source", {})
        self.disclaimer = spec.get("disclaimer", "")
        k_conv = spec.get("conic_convention", "k")     # "k" or "K=k+1"
        self.surfaces = []
        for row in spec["surfaces"]:
            glass = None
            if row.get("nd") not in (None, 1.0):
                glass = ModelGlass(nd=row["nd"], vd=row["vd"], pgf=row.get("pgf"),
                                   name=row.get("glass", ""))
            asph = row.get("asph") or {}
            conic = float(asph.get("k", 0.0))
            if asph and k_conv == "K=k+1":
                conic -= 1.0
            coeffs = {int(key[1:]): float(val) for key, val in asph.items()
                      if key.startswith("A") and float(val) != 0.0}
            self.surfaces.append(SurfaceSpec(radius=_parse_radius(row.get("r")), thickness=row["d"],
                                             glass=glass, semi_diameter=row.get("sd"),
                                             stop=bool(row.get("stop")), conic=conic, asphere=coeffs))
        self.stop_index = next(i for i, s in enumerate(self.surfaces) if s.stop)

        z = spec["zoom"]
        self.positions_efl = np.asarray(z["efl"], float)
        self.positions_fno = np.asarray(z["fno"], float)
        self.is_zoom = len(self.positions_efl) > 1
        self._u = np.log(self.positions_efl)
        self.gaps_inf = {k: np.asarray(v, float) for k, v in z["gaps"].items()}
        foc = spec.get("focus", {})
        self.close_distance = foc.get("close_distance_mm")          # from the sensor
        self.close_reference = foc.get("distance_reference", "image")
        self.gaps_close = {k: np.asarray(v, float) for k, v in foc.get("close_gaps", {}).items()}
        self.focus_group = foc.get("group")    # {"gap": +1/-1, ...} if no close table
        mfd = spec.get("min_focus_mm", self.close_distance or 0.0) or 0.0
        self._mfd = np.atleast_1d(np.asarray(mfd, float))   # per zoom position, or one value
        self.sensor_mm = tuple(spec.get("sensor_mm", MFT_SENSOR_MM))
        self.max_image_height = 0.5 * math.hypot(*self.sensor_mm)
        self._interp = {k: self._make_interp(v) for k, v in self.gaps_inf.items()}
        self._interp_close = {k: self._make_interp(v) for k, v in self.gaps_close.items()}
        self.clear_apertures = None   # filled by size_clear_apertures (imaging.analysis)
        sds = [s.semi_diameter for s in self.surfaces]
        if all(sd is not None for i, sd in enumerate(sds) if i != self.stop_index):
            self.clear_apertures = np.array([sd if sd is not None else 0.0 for sd in sds], float)

    # --- loading -----------------------------------------------------------

    @classmethod
    def load(cls, lens_id: str, directory: str = LENS_DIR) -> "Lens":
        with open(os.path.join(directory, f"{lens_id}.json"), encoding="utf8") as f:
            return cls(json.load(f))

    # --- zoom ----------------------------------------------------------------

    def _make_interp(self, values):
        if not self.is_zoom:
            return lambda u: float(values[0])
        return PchipInterpolator(self._u, values)

    def u_of(self, zoom: float) -> float:
        zoom = min(max(zoom, 0.0), 1.0)
        return self._u[0] + zoom * (self._u[-1] - self._u[0])

    def nominal_efl(self, zoom: float) -> float:
        return float(math.exp(self.u_of(zoom)))

    def zoom_for_efl(self, efl: float) -> float:
        """Zoom parameter whose nominal (log-interpolated) EFL is `efl`."""
        if not self.is_zoom:
            return 0.0
        return float(np.clip((math.log(efl) - self._u[0]) / (self._u[-1] - self._u[0]), 0.0, 1.0))

    def min_focus(self, zoom: float) -> float:
        """Minimum focus distance (mm from the sensor) at this zoom position."""
        if len(self._mfd) == 1 or not self.is_zoom:
            return float(self._mfd[0])
        u = np.linspace(self._u[0], self._u[-1], len(self._mfd))
        return float(np.interp(self.u_of(zoom), u, self._mfd))

    def max_aperture(self, zoom: float) -> float:
        if not self.is_zoom:
            return float(self.positions_fno[0])
        return float(np.interp(self.u_of(zoom), self._u, self.positions_fno))

    def gaps_at(self, zoom: float, delta: float = 0.0) -> dict:
        u = self.u_of(zoom)
        gaps = {k: float(f(u)) for k, f in self._interp.items()}
        for k, d in self.focus_direction(zoom).items():
            gaps[k] = gaps.get(k, 0.0) + delta * d
        return gaps

    def focus_direction(self, zoom: float) -> dict:
        """Gap change per unit focus parameter delta (delta = 1: the tabulated
        close-focus gaps)."""
        if self._interp_close:
            u = self.u_of(zoom)
            out = {}
            for k, f in self._interp_close.items():
                d = float(f(u)) - float(self._interp[k](u))
                if abs(d) > 1e-9:
                    out[k] = d
            return out
        if self.focus_group:
            return {k: float(v) for k, v in self.focus_group.items()}
        return {}

    # --- building ------------------------------------------------------------

    def thicknesses(self, gaps: dict) -> np.ndarray:
        return np.array([gaps[s.thickness] if isinstance(s.thickness, str) else float(s.thickness)
                         for s in self.surfaces])

    def _paraxial(self, gaps: dict, wavelength_um: float, stop=None) -> ParaxialSystem:
        n = [s.glass.index_at(wavelength_um) if s.glass else 1.0 for s in self.surfaces]
        return ParaxialSystem(c=[s.curvature for s in self.surfaces], t=self.thicknesses(gaps),
                              n=n, n0=1.0, stop=self.stop_index if stop is None else stop)

    def _focus_residual(self, zoom, delta, object_distance, wl):
        gaps = self.gaps_at(zoom, delta)
        ps = self._paraxial(gaps, wl)
        track = ps.image_z
        s = None if object_distance is None else object_distance - track
        return image_distance(ps, s) - ps.t[-1]

    def solve_focus(self, zoom: float, object_distance: float = None,
                    wavelength_um: float = FRAUNHOFER_D_UM) -> float:
        """Focus parameter delta that puts the paraxial image on the sensor."""
        if not self.focus_direction(zoom):
            return 0.0
        f = lambda d: self._focus_residual(zoom, d, object_distance, wavelength_um)
        # delta is a fraction of the tabulated close-focus travel, or mm of
        # travel for a "group" spec; widen the bracket outward from 0 until it
        # straddles the root
        limit = 6.0 if self._interp_close else 60.0
        step = 0.25 if self._interp_close else 2.0
        lo, hi = -step, step
        flo, fhi = f(lo), f(hi)
        while flo * fhi > 0 and hi < limit:
            lo, hi = lo - step, hi + step
            flo, fhi = f(lo), f(hi)
        if flo * fhi > 0:
            raise ValueError("cannot focus at this distance (beyond the focus range)")
        return brentq(f, lo, hi, xtol=1e-12)

    def configure(self, state: LensState, wavelength_um: float = FRAUNHOFER_D_UM) -> LensConfig:
        zoom = min(max(state.zoom, 0.0), 1.0) if self.is_zoom else 0.0
        delta = self.solve_focus(zoom, state.object_distance, wavelength_um)
        gaps = self.gaps_at(zoom, delta)
        ps = self._paraxial(gaps, wavelength_um)
        sensor_z = ps.image_z
        s = None if state.object_distance is None else state.object_distance - sensor_z

        fmax = self.max_aperture(zoom)
        fno = fmax if state.f_number is None else max(state.f_number, fmax)
        unit = first_order(ps, 1.0, s)
        efl_inf = first_order(ps, 1.0, None).efl
        stop_radius = efl_inf / (2.0 * fno) / abs(unit.stop_to_ep_scale)
        fo = first_order(ps, stop_radius, s)

        vertices = ps.vertices
        elements = []
        for i, sp in enumerate(self.surfaces):
            if i == self.stop_index:
                sd = stop_radius
            elif self.clear_apertures is not None:
                sd = float(self.clear_apertures[i])
            else:
                sd = _AUTO_SD
            z0 = float(vertices[i])
            if sp.stop and math.isinf(sp.radius):
                surf = PlaneSurface(vertex_z=z0, semi_diameter=sd)
            elif sp.is_aspheric:
                surf = EvenAsphereSurface(vertex_z=z0, semi_diameter=sd, radius=0.0 if math.isinf(sp.radius)
                                          else sp.radius, conic_constant=sp.conic, coefficients=sp.asphere)
            elif math.isinf(sp.radius):
                surf = PlaneSurface(vertex_z=z0, semi_diameter=sd)
            else:
                surf = SphericalSurface(vertex_z=z0, semi_diameter=sd, radius=sp.radius)
            elements.append(SurfaceElement(surface=surf, material_after=sp.glass or 1.0,
                                           passthrough=(i == self.stop_index and math.isinf(sp.radius))))
        system = OpticalSystem(elements=elements, initial_medium=1.0, stop_index=self.stop_index)
        return LensConfig(lens=self, state=LensState(zoom, state.object_distance, fno), system=system,
                          gaps=gaps, vertices=vertices, sensor_z=sensor_z, stop_index=self.stop_index,
                          stop_radius=stop_radius, focus_delta=delta, max_f_number=fmax,
                          paraxial=ps, first=fo)


def available_lenses(directory: str = LENS_DIR) -> list:
    if not os.path.isdir(directory):
        return []
    return sorted(f[:-5] for f in os.listdir(directory) if f.endswith(".json"))
