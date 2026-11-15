"""Ray launching for a configured camera lens (imaging.prescription.LensConfig):
fields given by image height on the sensor, pupil coordinates normalized to
the aperture stop, real-ray aiming.

Pupil coordinates (px, py) in [-1, 1] are positions in the aperture stop
in units of the stop radius, so (0, 0) is the chief ray and the unit circle
is the full aperture -- the stop-referenced convention of
wavefront.compute_wavefront. Rays are aimed (wavefront._aim_through_stop)
starting from the *paraxial entrance pupil*, which keeps the Newton
iteration inside the lens for retrofocus wide-angles whose entrance pupil
sits far behind the front element.

A field is given by its image height on the sensor (mm, along +y): the
object-space field angle (or object height, for a finite object) whose d-line
chief ray lands at that height is found by a secant iteration started from
the paraxial value. Aiming is done at one reference wavelength and the same
launch rays are then traced at every wavelength (the usual lens-design
convention: the pupil is defined in object space at the primary wavelength).
"""

import math
from dataclasses import dataclass

import numpy as np

from ..materials import FRAUNHOFER_D_UM
from ..raytrace import collimated_origins, field_direction, trace_bundle
from ..wavefront import _aim_through_stop

REF_WL = FRAUNHOFER_D_UM


@dataclass
class Field:
    """Object-space description of one field point."""

    image_height: float          # target sensor height (mm)
    angle: float = 0.0           # radians (object at infinity)
    object_height: float = 0.0   # mm (finite object)
    finite: bool = False


def _object_point(cfg, field: Field, x_scale=0.0):
    s = cfg.object_distance_from_first
    return np.array([x_scale, field.object_height, -s])


def _initial_launch(cfg, field: Field, pupil_xy):
    """Paraxial-EP starting guess for _aim_through_stop's unknowns."""
    fo = cfg.first
    ep = np.asarray(pupil_xy, float) * cfg.stop_radius * fo.stop_to_ep_scale
    if not field.finite:
        d = field_direction(field.angle)
        t = (0.0 - fo.entrance_pupil_z) / d[2]
        return ep + t * d[:2]                    # crossing of the first vertex plane
    obj = _object_point(cfg, field)
    dz = fo.entrance_pupil_z - obj[2]
    return (ep - obj[:2]) / dz                   # slopes from the object point


def launch(cfg, field: Field, pupil_xy, wavelength_um=REF_WL, aim=True):
    """Origins and directions of rays through the given stop coordinates."""
    pupil_xy = np.atleast_2d(np.asarray(pupil_xy, float))
    xy_stop = pupil_xy * cfg.stop_radius
    p0 = _initial_launch(cfg, field, pupil_xy)
    direction = field_direction(field.angle) if not field.finite else None
    obj = _object_point(cfg, field) if field.finite else None
    if aim:
        return _aim_through_stop(cfg.system, wavelength_um, xy_stop, direction, obj, iterations=20,
                                 initial=p0)
    if not field.finite:
        return (collimated_origins(cfg.system, p0[:, 0], p0[:, 1], direction),
                np.tile(direction, (len(p0), 1)))
    d = np.column_stack([p0[:, 0], p0[:, 1], np.ones(len(p0))])
    return np.tile(obj, (len(p0), 1)), d / np.linalg.norm(d, axis=1, keepdims=True)


def sensor_hits(cfg, origins, dirs, wavelength_um, z=None):
    """Trace and intersect with the sensor plane (or plane z). Returns
    (xy (N, 2) with NaN for lost rays, BundleResult)."""
    res = trace_bundle(origins, dirs, wavelength_um, cfg.system)
    z = cfg.sensor_z if z is None else z
    t = (z - res.final_point[:, 2]) / res.final_dir[:, 2]
    xy = res.final_point[:, :2] + t[:, None] * res.final_dir[:, :2]
    xy[~res.valid] = np.nan
    return xy, res


def chief_height(cfg, field: Field, wavelength_um=REF_WL, aim=True):
    o, d = launch(cfg, field, [[0.0, 0.0]], REF_WL, aim=aim)
    xy, _ = sensor_hits(cfg, o, d, wavelength_um)
    return float(xy[0, 1])


def field_for_height(cfg, image_height: float, tol=1e-6, aim=True) -> Field:
    """Field whose d-line chief ray lands at `image_height` on the sensor."""
    finite = cfg.object_distance_from_first is not None
    if image_height == 0.0:
        return Field(0.0, finite=finite)
    efl = cfg.first.efl
    if not finite:
        make = lambda v: Field(image_height, angle=v)
        v0 = math.atan(image_height / efl)
        v1 = v0 * 0.97
    else:
        m = cfg.first.magnification
        make = lambda v: Field(image_height, object_height=v, finite=True)
        v0 = image_height / m
        v1 = v0 * 0.97
    h0 = chief_height(cfg, make(v0), aim=aim) - image_height
    h1 = chief_height(cfg, make(v1), aim=aim) - image_height
    for _ in range(30):
        if not (np.isfinite(h0) and np.isfinite(h1)):
            raise ValueError(f"chief ray lost for image height {image_height:.3f} mm")
        if abs(h1) < tol or h1 == h0:
            break
        v0, v1 = v1, v1 - h1 * (v1 - v0) / (h1 - h0)
        h0, h1 = h1, chief_height(cfg, make(v1), aim=aim) - image_height
    return make(v1)


def pupil_grid(n: int):
    """Square grid of stop coordinates inside the unit circle (n across)."""
    c = (np.arange(n) - (n - 1) / 2) / ((n - 1) / 2) if n > 1 else np.zeros(1)
    gx, gy = np.meshgrid(c, c)
    keep = gx ** 2 + gy ** 2 <= 1.0 + 1e-12
    return np.column_stack([gx[keep], gy[keep]])


def pupil_polar(n_rings: int, n_arms: int):
    """Equal-area polar samples, chief ray first."""
    # outer ring at 99.5% of the stop: rays aimed at the d line land a hair
    # outside the stop at other wavelengths (pupil spherochromatism); a ring
    # exactly on the edge would be clipped there, an artifact of the sampling
    r = np.sqrt(np.arange(1, n_rings + 1) / n_rings) * 0.995
    a = 2 * np.pi * (np.arange(n_arms) + 0.5) / n_arms
    rr, aa = np.meshgrid(r, a)
    pts = np.column_stack([(rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel()])
    return np.vstack([[0.0, 0.0], pts])
