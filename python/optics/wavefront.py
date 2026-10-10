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

from .raytrace import (axis_crossing_z, collimated_origins, field_direction, point_at_z,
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


def _compute(system, wavelength_um, direction, sample_xy, ref_radius=None, paraxial_fraction=1e-3):
    first = system.elements[0].surface
    a = first.semi_diameter
    delta = paraxial_fraction * a
    ring = np.array([[delta * math.cos(t), delta * math.sin(t)]
                     for t in np.linspace(0, 2 * math.pi, 8, endpoint=False)])
    all_xy = np.vstack([[0.0, 0.0], ring, sample_xy])      # [chief, paraxial ring, samples]

    origins = collimated_origins(system, all_xy[:, 0], all_xy[:, 1], direction)
    dirs = np.tile(direction, (len(all_xy), 1))
    res = trace_bundle(origins, dirs, wavelength_um, system)
    if not res.valid[0]:
        raise ValueError("chief ray was vignetted -- check system geometry / field angle")

    para = slice(0, 9)   # chief + ring
    ok = res.valid[para]
    q = _ls_ray_intersection(res.final_point[para][ok], res.final_dir[para][ok])

    chief_p, chief_d = res.final_point[0], res.final_dir[0]
    if (q - chief_p) @ chief_d <= 0:
        raise ValueError("image is virtual (focus behind the last surface); not supported")
    radius = ref_radius or float(np.linalg.norm(q - chief_p))

    n0 = _index_of(system.initial_medium, wavelength_um)
    d0 = np.asarray(direction)

    def to_sphere(p, d, opl, org, idx):
        """OPL from the incoming plane wave (through the chief origin) to the
        reference sphere, and the sphere hit point."""
        pq = p - q
        b = np.sum(d * pq, axis=-1)
        c = np.sum(pq * pq, axis=-1) - radius * radius
        t = -b - np.sqrt(np.maximum(b * b - c, 0.0))
        s = p + t[..., None] * d
        w = (org - origins[0]) @ d0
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
                      ref_radius: float = None) -> Wavefront:
    """Wave aberration of `system` for a collimated beam (object at
    infinity) arriving at the given field angles (radians); see module
    docstring for the definitions."""
    direction = field_direction(field_angle_y, field_angle_x)
    aperture = system.elements[0].surface.semi_diameter
    samples = polar_pupil_samples(aperture, n_rings, n_arms)
    return _compute(system, wavelength_um, direction, samples, ref_radius=ref_radius)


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
