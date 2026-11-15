"""Optical path difference (OPD) extraction: the bridge from ray tracing
to wave optics.

`compute_wavefront` traces a polar grid of collimated rays (an object at
infinity, any field angle) through the system and returns the wave
aberration the way lens-design tools define it:

* The image point Q is the least-squares intersection of a tiny ring of
  near-chief rays (the paraxial image of that field point; for an
  astigmatic field it lands between the two line foci).
* The reference sphere is centered on Q and passes through the chief ray's
  last surface point. (Its radius only enters at second order in the ray
  aberration -- a ray that misses Q by e meets two concentric spheres
  (R1 - R2)/cos(alpha) apart, cos(alpha) = 1 - e^2/2R^2 -- so using the last
  surface instead of the exact exit pupil is harmless; the exit-pupil
  *coordinates* below are angular quantities scaled by this same R, so the
  diffraction scaling stays consistent. `tests/test_wavefront.py` checks the
  insensitivity to R.)
* Every ray's optical path is accumulated from a plane wavefront (normal to
  the incoming beam) through the system to the reference sphere. OPD is that
  path minus the chief ray's, in waves. Positive OPD = the ray took longer
  (its wave lags), and the pupil function uses phase +2*pi*OPD, which with
  numpy's FFT sign gives PSF coordinates that agree with the ray trace's
  image-plane coordinates (checked against the geometric spot centroid in
  `tests/test_wavefront.py`).
* Each ray's position on the reference sphere, projected onto the plane
  perpendicular to the chief ray (basis e1, e2), gives its *exit-pupil*
  coordinates. Pupil distortion, mirror reflection, and a folded beam are
  therefore all handled automatically: `Wavefront.to_grid` resamples
  OPD onto a regular exit-pupil grid for the FFT.

Entrance pupil convention: the clear aperture of the first surface, in its
vertex plane. Real vignetting (rays that miss a later surface) shrinks the
valid pupil automatically.

Obstructions (a Newtonian's secondary shadow, spider vanes) are *not*
traced; they are masks applied on the regular grid (diffraction.py).

Scalar (non-vectorial) wave optics only: see DESIGN.md section 4.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from .raytrace import (OpticalSystem, axis_crossing_z, collimated_origins, field_direction,
                       trace_bundle, trace_heights, _index_of)


@dataclass
class Wavefront:
    """Result of compute_wavefront. All arrays cover valid rays only."""

    wavelength_um: float
    xi: np.ndarray             # (M,) exit-pupil coordinate along e1, mm (relative to Q, on the reference sphere)
    eta: np.ndarray            # (M,) exit-pupil coordinate along e2, mm
    opd_waves: np.ndarray      # (M,) OPD relative to the chief ray
    entrance_xy: np.ndarray    # (M, 2) entrance-pupil positions of these rays, mm
    image_point: np.ndarray    # (3,) Q
    chief_point: np.ndarray    # (3,) chief ray's last surface hit
    chief_dir: np.ndarray      # (3,) chief ray's final direction (unit)
    e1: np.ndarray             # (3,) image-plane / exit-pupil basis vectors
    e2: np.ndarray
    ref_radius: float          # reference sphere radius R, mm
    final_points: np.ndarray   # (M, 3) last surface hits
    final_dirs: np.ndarray     # (M, 3)
    n_total: int               # rays launched (valid fraction = M / n_total)

    @property
    def pupil_radius_mm(self) -> float:
        return float(np.max(np.hypot(self.xi, self.eta)))

    @property
    def na_image(self) -> float:
        """Image-space numerical aperture sin(alpha_max) of the traced cone
        (angular radius of the exit pupil as seen from Q)."""
        return self.pupil_radius_mm / self.ref_radius

    def to_grid(self, n: int, pupil_radius_mm: float = None):
        """Resample onto a regular n x n exit-pupil grid (array index
        [iy, ix] <-> (eta, xi); pixel pitch 2*rho/n; center between pixels
        n/2-1 and n/2, matching diffraction.circular_aperture_mask).

        Returns (opd_waves[n, n], mask[n, n], pupil_radius_mm). `mask` is 1
        inside the (possibly vignetted) traced pupil, 0 outside; OPD is 0
        outside it. pupil_radius_mm defaults to the farthest traced ray.
        """
        rho = pupil_radius_mm or self.pupil_radius_mm
        pitch = 2.0 * rho / n
        coords = (np.arange(n) - (n - 1) / 2.0) * pitch
        gx, gy = np.meshgrid(coords, coords)
        interp = LinearNDInterpolator(np.stack([self.xi, self.eta], axis=1), self.opd_waves,
                                      fill_value=np.nan)
        opd = interp(gx, gy)
        mask = np.isfinite(opd).astype(float)
        return np.where(mask > 0, opd, 0.0), mask, rho

    def rms_waves(self, n: int = 128) -> float:
        """RMS wavefront error over the pupil, piston removed (waves)."""
        opd, mask, _ = self.to_grid(n)
        v = opd[mask > 0]
        return float(np.sqrt(np.mean((v - v.mean()) ** 2)))

    def spot_offsets(self):
        """Geometric image-plane positions of the rays relative to Q, in the
        (e1, e2) basis, on the plane through Q perpendicular to the chief
        ray. Returns (ex, ey) arrays in mm."""
        t = (self.chief_dir @ (self.image_point - self.final_points).T) / (self.final_dirs @ self.chief_dir)
        pts = self.final_points + t[:, None] * self.final_dirs - self.image_point
        return pts @ self.e1, pts @ self.e2


def _basis(chief_dir):
    """Right-handed (e1, e2, chief_dir): e1 from the global axis least
    aligned with the chief ray (x on ties), e2 = chief_dir x e1."""
    helper = np.zeros(3)
    helper[int(np.argmin(np.abs(chief_dir)))] = 1.0
    e1 = helper - (helper @ chief_dir) * chief_dir
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(chief_dir, e1)


def _ls_ray_intersection(points, dirs):
    """Point minimizing the summed squared distance to the lines
    (points[i], dirs[i]) -- the least-squares 'focus' of a ray bundle."""
    a = np.zeros((3, 3))
    b = np.zeros(3)
    for p, d in zip(points, dirs):
        proj = np.eye(3) - np.outer(d, d)
        a += proj
        b += proj @ p
    return np.linalg.solve(a, b)


def pupil_radius(system) -> float:
    """Radius of the pupil the sample coordinates refer to: the stop's clear
    aperture if the system defines one, else the first surface's."""
    idx = system.stop_index if system.stop_index is not None else 0
    return system.elements[idx].surface.semi_diameter


def _stop_plane(system):
    """(z of the stop plane, (x, y) of its center) for stop-referenced pupil
    coordinates. The stop is treated as untilted (a plane at its vertex)."""
    s = system.elements[system.stop_index].surface
    return s.vertex_z, np.asarray(s.decenter, dtype=float)


def _aim_through_stop(system, wavelength_um, xy, direction, object_point, iterations=12, tol=1e-10,
                      initial=None):
    """Ray aiming: find launch parameters so that each ray, after refracting
    through the surfaces ahead of the stop, crosses the stop plane at the
    requested (x, y) (relative to the stop center). Newton iteration with a
    finite-difference 2x2 Jacobian per ray (all rays at once).

    Collimated light (object_point None): the unknown is where the ray crosses
    the first surface's vertex plane, direction fixed. Finite object: the
    unknown is the (slope_x, slope_y) of the ray leaving the object point.
    `initial` optionally gives the starting launch parameters (N, 2) -- e.g.
    from the paraxial entrance pupil, which matters for wide-angle /
    retrofocus lenses where the entrance pupil is far from the first vertex
    and the default start would miss the front element.
    Returns (origins, directions); rays that cannot be aimed (vignetted ahead
    of the stop) keep their last estimate and are rejected by the full trace."""
    k = system.stop_index
    z_stop, center = _stop_plane(system)
    target = xy + center
    head = OpticalSystem(elements=system.elements[:k], initial_medium=system.initial_medium)
    first = system.elements[0].surface
    n = len(xy)

    if object_point is None:
        d0 = np.asarray(direction, dtype=float)

        def launch(p):
            return collimated_origins(system, p[:, 0], p[:, 1], d0), np.tile(d0, (len(p), 1))

        p = target.copy()
        step = 1e-5
    else:
        obj = np.asarray(object_point, dtype=float)

        def launch(p):
            d = np.stack([p[:, 0], p[:, 1], np.ones(len(p))], axis=1)
            return np.tile(obj, (len(p), 1)), d / np.linalg.norm(d, axis=1, keepdims=True)

        aim = np.stack([target[:, 0], target[:, 1], np.full(n, z_stop)], axis=1) - obj
        p = aim[:, :2] / aim[:, 2:3]
        step = 1e-7

    def stop_hit(params):
        o, d = launch(params)
        res = trace_bundle(o, d, wavelength_um, head)
        pt, dr = res.final_point, res.final_dir
        t = (z_stop - pt[:, 2]) / dr[:, 2]
        hit = pt[:, :2] + t[:, None] * dr[:, :2]
        return np.where(res.valid[:, None], hit, np.nan)

    if initial is not None:
        p = np.array(initial, dtype=float)
    for _ in range(iterations):
        f0 = stop_hit(p) - target
        if not np.isfinite(f0).any() or np.nanmax(np.abs(f0)) < tol:
            break
        jx = (stop_hit(p + [step, 0.0]) - target - f0) / step
        jy = (stop_hit(p + [0.0, step]) - target - f0) / step
        det = jx[:, 0] * jy[:, 1] - jy[:, 0] * jx[:, 1]
        dx = (f0[:, 0] * jy[:, 1] - jy[:, 0] * f0[:, 1]) / det
        dy = (jx[:, 0] * f0[:, 1] - f0[:, 0] * jx[:, 1]) / det
        upd = np.stack([dx, dy], axis=1)
        p = np.where(np.isfinite(upd), p - upd, p)
    return launch(p)


def _compute(system, wavelength_um, direction, sample_xy, ref_radius=None, paraxial_fraction=1e-3,
             object_point=None, image_plane_z=None, launch=None):
    a = pupil_radius(system)
    delta = paraxial_fraction * a
    ring = np.array([[delta * math.cos(t), delta * math.sin(t)]
                     for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)])
    all_xy = np.vstack([[0.0, 0.0], ring, sample_xy])      # [chief, paraxial ring, samples]

    if launch is not None:
        origins, dirs = launch
    elif system.stop_index is not None:
        origins, dirs = _aim_through_stop(system, wavelength_um, all_xy, direction, object_point)
    elif object_point is None:
        origins = collimated_origins(system, all_xy[:, 0], all_xy[:, 1], direction)
        dirs = np.tile(direction, (len(all_xy), 1))
    else:
        first = system.elements[0].surface
        origins = np.tile(np.asarray(object_point, dtype=float), (len(all_xy), 1))
        dirs = np.stack([all_xy[:, 0] + first.decenter[0], all_xy[:, 1] + first.decenter[1],
                         np.full(len(all_xy), first.vertex_z)], axis=1) - origins
    res = trace_bundle(origins, dirs, wavelength_um, system)
    if not res.valid[0]:
        raise ValueError("chief ray was vignetted -- check system geometry / field angle")

    para = slice(0, 9)   # chief + ring
    ok = res.valid[para]
    q = _ls_ray_intersection(res.final_point[para][ok], res.final_dir[para][ok])

    chief_p, chief_d = res.final_point[0], res.final_dir[0]
    if image_plane_z is not None:
        # fixed detector: reference the wave to where the chief ray meets the
        # sensor plane, so focus error shows up in the OPD as defocus
        q = chief_p + (image_plane_z - chief_p[2]) / chief_d[2] * chief_d
    if (q - chief_p) @ chief_d <= 0:
        raise ValueError("image is virtual (focus behind the last surface); not supported")
    radius = ref_radius or float(np.linalg.norm(q - chief_p))

    n0 = _index_of(system.initial_medium, wavelength_um)
    d0 = np.asarray(direction)
    collimated = object_point is None

    def to_sphere(p, d, opl, org, idx):
        """OPL from the incoming wavefront (plane through the chief origin for
        collimated light; the object point itself for a finite object) to the
        reference sphere, and the sphere hit point."""
        pq = p - q
        b = np.sum(d * pq, axis=-1)
        c = np.sum(pq * pq, axis=-1) - radius * radius
        t = -b - np.sqrt(np.maximum(b * b - c, 0.0))
        s = p + t[..., None] * d
        w = (org - origins[0]) @ d0 if collimated else 0.0
        return n0 * w + opl + idx * t, s

    opl_ref, s_all = to_sphere(res.final_point, res.final_dir, res.opl, origins, res.final_index)
    opd_mm = opl_ref - opl_ref[0]

    smp = slice(9, None)
    good = res.valid[smp]
    e1, e2 = _basis(chief_d)
    v = s_all[smp][good] - q
    return Wavefront(
        wavelength_um=wavelength_um,
        xi=v @ e1, eta=v @ e2,
        opd_waves=opd_mm[smp][good] / (wavelength_um * 1e-3),
        entrance_xy=sample_xy[good],
        image_point=q, chief_point=chief_p, chief_dir=chief_d, e1=e1, e2=e2,
        ref_radius=radius,
        final_points=res.final_point[smp][good], final_dirs=res.final_dir[smp][good],
        n_total=len(sample_xy),
    )


def polar_pupil_samples(aperture_radius: float, n_rings: int, n_arms: int, edge_margin: float = 1e-6):
    """Polar sample points (equal-area rings) over a circular pupil,
    including a ring at the edge (so the interpolated pupil boundary is
    accurate); the center ray is implicit (the chief ray)."""
    radii = aperture_radius * (1 - edge_margin) * np.sqrt(np.arange(1, n_rings + 1) / n_rings)
    ang = 2 * math.pi * (np.arange(n_arms) + 0.5) / n_arms
    rr, aa = np.meshgrid(radii, ang)
    return np.stack([(rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel()], axis=1)


def compute_wavefront(system, wavelength_um: float, field_angle_y: float = 0.0,
                      field_angle_x: float = 0.0, n_rings: int = 40, n_arms: int = 96,
                      ref_radius: float = None, object_distance: float = None,
                      image_plane_z: float = None) -> Wavefront:
    """Wave aberration of `system` for a point source at the given field
    angles (radians); see module docstring for the definitions.

    object_distance=None: object at infinity (collimated beam). Otherwise a
    point object `object_distance` mm in front of the first surface's vertex,
    along the field direction (finite conjugates; the image point and the
    reference sphere are then found for that conjugate).

    The pupil is the first surface's aperture, or -- when
    `system.stop_index` is set -- the aperture stop, in which case rays are
    iteratively aimed through the stop (ray aiming) and the sample
    coordinates (`entrance_xy`) are positions in the stop plane.

    image_plane_z: if given, the image point is where the chief ray crosses
    this plane (a fixed sensor) instead of the paraxial focus of the field,
    so any focus error appears as defocus in the OPD."""
    direction = field_direction(field_angle_y, field_angle_x)
    samples = polar_pupil_samples(pupil_radius(system), n_rings, n_arms)
    object_point = None
    if object_distance is not None:
        first = system.elements[0].surface
        object_point = np.array([first.decenter[0], first.decenter[1], first.vertex_z]) \
            - object_distance * direction
    return _compute(system, wavelength_um, direction, samples, ref_radius=ref_radius,
                    object_point=object_point, image_plane_z=image_plane_z)


def paraxial_focus_z(system, field_angle: float = 0.0, wavelength_um: float = 0.5876,
                      height: float = 1e-4) -> float:
    """Locate the paraxial (near-axis) focus on the z axis via a single
    very-small-height ray (rotationally symmetric, unfolded systems)."""
    result = trace_heights(system, field_angle, [wavelength_um], [height])[wavelength_um][0]
    if result.vignetted:
        raise ValueError("paraxial reference ray was vignetted -- check system geometry")
    return axis_crossing_z(result.path[-1], result.final_direction)


def opd_radial_profile(system, wavelength_um: float, n_samples: int = 32, focus_z: float = None):
    """On-axis OPD (waves) along a pupil radius, relative to the chief ray,
    on the true reference sphere (compute_wavefront's definition). `focus_z`
    is accepted for backwards compatibility and ignored (the reference
    sphere is centered on the paraxial image found by the near-chief ring).

    Heights run from 1e-4 mm out to 99% of the aperture. Returns
    (heights_mm, opd_waves).
    """
    aperture = system.elements[0].surface.semi_diameter
    heights = np.linspace(1e-4, 0.99 * aperture, n_samples)
    xy = np.stack([np.zeros_like(heights), heights], axis=1)
    wf = _compute(system, wavelength_um, field_direction(0.0), xy)
    if len(wf.opd_waves) != n_samples:
        raise ValueError("some profile rays were vignetted")
    return heights, wf.opd_waves


def opd_map_from_radial_profile(shape, heights_mm: np.ndarray, opd_waves: np.ndarray,
                                 aperture_radius_px: float, aperture_radius_mm: float) -> np.ndarray:
    """Revolves a 1D on-axis radial OPD profile into a 2D map. Superseded
    by Wavefront.to_grid (true 2D, any field); kept for the rotationally
    symmetric on-axis case. Pixels outside the sampled height range get OPD
    0 rather than NaN."""
    ny, nx = shape
    y, x = np.indices(shape).astype(float)
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    r_px = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    r_mm = r_px / aperture_radius_px * aperture_radius_mm
    return np.interp(r_mm, heights_mm, opd_waves, left=0.0, right=0.0)
