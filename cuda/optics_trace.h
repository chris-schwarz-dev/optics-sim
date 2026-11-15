/*
 * optics_trace.h -- exact sequential ray tracer, one ray per call.
 *
 * Single source of truth for the CUDA kernel AND the plain-C++ reference:
 * the same text compiles as
 *   - host C++ (g++/MSVC/clang)           -> cuda/optics_trace_cli.cpp
 *   - device code via nvcc                -> cuda/optics_trace.cu
 *   - device code via NVRTC (CuPy)        -> python/optics/gpu.py
 * and is validated against the NumPy tracer (python/optics/raytrace.py) in
 * python/tests/test_gpu_port.py. It mirrors that tracer line for line:
 * conic/plane intersection from the implicit conic equation (surfaces.py),
 * vector Snell's law / reflection (raytrace.py), tilt + decenter, elliptical
 * clear apertures, optical path length accumulation.
 *
 * Precision: `real` is double by default; compile with -DOPT_REAL=float for
 * the single-precision (fast on consumer GPUs) variant.
 *
 * Surface table layout, OPT_SURF_STRIDE reals per surface (the host resolves
 * wavelength-dependent glass indices before launch):
 *   [0] c = 1/R (0 = plane)   [1] conic constant k
 *   [2] semi_diameter         [3] aperture_aspect (local-y semi-axis ratio)
 *   [4..6]  vertex (x, y, z)
 *   [7..15] rotation R, row-major, local -> global
 *   [16] kind: 0 refract, 1 mirror, 2 pass-through (aperture stop)
 *   [17] refractive index after the surface
 */
#ifndef OPTICS_TRACE_H
#define OPTICS_TRACE_H

#if defined(__CUDACC_RTC__)
#define OPT_HD __device__
#elif defined(__CUDACC__)
#define OPT_HD __host__ __device__
#else
#define OPT_HD
#include <math.h>
#endif

#ifndef OPT_REAL
#define OPT_REAL double
#endif
typedef OPT_REAL real;

#define OPT_SURF_STRIDE 18

OPT_HD static inline int opt_in_aperture(real x, real y, real semi, real aspect) {
    real a = x / semi;
    real b = y / (semi * aspect);
    return a * a + b * b <= (real)1;
}

/* Nearest forward root inside the clear aperture, in the surface's local
 * frame. Returns 1 on a hit and fills t, point p, unit normal n. */
OPT_HD static inline int opt_intersect_local(real c, real k, real semi, real aspect,
                                              const real o[3], const real d[3],
                                              real *t_out, real p[3], real n[3]) {
    const real EPS_T = (real)1e-9;
    if (c == (real)0) { /* plane: z = 0 */
        if (fabs(d[2]) <= (real)1e-14) return 0;
        real t = -o[2] / d[2];
        if (!(t > EPS_T)) return 0;
        real x = o[0] + t * d[0], y = o[1] + t * d[1];
        if (!opt_in_aperture(x, y, semi, aspect)) return 0;
        *t_out = t;
        p[0] = x; p[1] = y; p[2] = (real)0;
        n[0] = (real)0; n[1] = (real)0; n[2] = (real)-1;
        return 1;
    }

    real A = c * (d[0] * d[0] + d[1] * d[1] + ((real)1 + k) * d[2] * d[2]);
    real B = (real)2 * c * (o[0] * d[0] + o[1] * d[1] + ((real)1 + k) * o[2] * d[2]) - (real)2 * d[2];
    real C = c * (o[0] * o[0] + o[1] * o[1] + ((real)1 + k) * o[2] * o[2]) - (real)2 * o[2];

    real roots[2];
    int nroots;
    if (fabs(A) < (real)1e-14) { /* degenerates to linear */
        if (B == (real)0) return 0;
        roots[0] = -C / B;
        nroots = 1;
    } else {
        real disc = B * B - (real)4 * A * C;
        if (disc < (real)0) return 0;
        /* numerically stable roots: q = -(B + sign(B) sqrt(disc)) / 2, roots q/A and C/q
         * (avoids cancellation between B and sqrt(disc), important in float32) */
        real sq = sqrt(disc);
        real q = (real)-0.5 * (B + (B < (real)0 ? -sq : sq));
        if (q == (real)0) return 0; /* B = 0 and disc = 0: double root at t = 0, no forward hit */
        real r1 = q / A, r2 = C / q;
        roots[0] = r1 < r2 ? r1 : r2;
        roots[1] = r1 < r2 ? r2 : r1;
        nroots = 2;
    }

    for (int i = 0; i < nroots; ++i) {
        real t = roots[i];
        if (!(t > EPS_T)) continue;
        real x = o[0] + t * d[0], y = o[1] + t * d[1], z = o[2] + t * d[2];
        if (!opt_in_aperture(x, y, semi, aspect)) continue;
        /* only the sheet through the vertex: c z >= 0 and (1+k) c z <= 1
         * (otherwise a ray starting > 2|R| ahead of a surface concave toward
         * it hits the far side of the sphere first) */
        real cz = c * z;
        if (cz < (real)(-1e-6) || ((real)1 + k) * cz > (real)(1 + 1e-6)) continue;
        real nx = c * x, ny = c * y, nz = c * ((real)1 + k) * z - (real)1;
        real inv = (real)1 / sqrt(nx * nx + ny * ny + nz * nz);
        *t_out = t;
        p[0] = x; p[1] = y; p[2] = z;
        n[0] = nx * inv; n[1] = ny * inv; n[2] = nz * inv;
        return 1;
    }
    return 0;
}

/* Trace one ray through nsurf surfaces. n0 = index before the first surface.
 * Outputs: last hit point, direction after the last interaction, optical path
 * length up to the last hit, lost_at (-1 = made it through, else the surface
 * index where it missed or hit TIR), tir (1 if lost to total internal
 * reflection). Same semantics as raytrace.trace_bundle. */
OPT_HD static inline void optics_trace_ray(const real *surf, int nsurf, real n0,
                                           const real *origin, const real *direction,
                                           real *out_point, real *out_dir, real *out_opl,
                                           int *out_lost, int *out_tir) {
    real pos[3] = {origin[0], origin[1], origin[2]};
    real dn = sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]);
    real dir[3] = {direction[0] / dn, direction[1] / dn, direction[2] / dn};
    real idx = n0, opl = (real)0;
    int lost = -1, tir = 0;

    for (int s = 0; s < nsurf; ++s) {
        const real *sf = surf + (long long)s * OPT_SURF_STRIDE;
        const real *v = sf + 4;
        const real *R = sf + 7;

        /* global -> local: row-vector times R, i.e. R^T applied */
        real rel[3] = {pos[0] - v[0], pos[1] - v[1], pos[2] - v[2]};
        real lo[3], ld[3];
        for (int j = 0; j < 3; ++j) {
            lo[j] = rel[0] * R[0 * 3 + j] + rel[1] * R[1 * 3 + j] + rel[2] * R[2 * 3 + j];
            ld[j] = dir[0] * R[0 * 3 + j] + dir[1] * R[1 * 3 + j] + dir[2] * R[2 * 3 + j];
        }

        real t, lp[3], ln[3];
        if (!opt_intersect_local(sf[0], sf[1], sf[2], sf[3], lo, ld, &t, lp, ln)) {
            lost = s;
            break;
        }

        /* local -> global: R applied */
        real hit[3], nrm[3];
        for (int i = 0; i < 3; ++i) {
            hit[i] = R[i * 3 + 0] * lp[0] + R[i * 3 + 1] * lp[1] + R[i * 3 + 2] * lp[2] + v[i];
            nrm[i] = R[i * 3 + 0] * ln[0] + R[i * 3 + 1] * ln[1] + R[i * 3 + 2] * ln[2];
        }
        opl += idx * t;
        pos[0] = hit[0]; pos[1] = hit[1]; pos[2] = hit[2];

        real nlen = sqrt(nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]);
        nrm[0] /= nlen; nrm[1] /= nlen; nrm[2] /= nlen;

        real dot = dir[0] * nrm[0] + dir[1] * nrm[1] + dir[2] * nrm[2];
        if (sf[16] == (real)2) {
            /* pass-through (aperture stop): direction and index unchanged */
        } else if (sf[16] != (real)0) { /* mirror: d - 2 (d.n) n */
            dir[0] -= (real)2 * dot * nrm[0];
            dir[1] -= (real)2 * dot * nrm[1];
            dir[2] -= (real)2 * dot * nrm[2];
        } else { /* vector Snell, normal oriented against the ray */
            if (dot > (real)0) { nrm[0] = -nrm[0]; nrm[1] = -nrm[1]; nrm[2] = -nrm[2]; dot = -dot; }
            real n2 = sf[17];
            real mu = idx / n2;
            real cos_i = -dot;
            real sin2_t = mu * mu * ((real)1 - cos_i * cos_i);
            if (sin2_t > (real)1) {
                lost = s;
                tir = 1;
                break;
            }
            real cos_t = sqrt((real)1 - sin2_t);
            real k = mu * cos_i - cos_t;
            dir[0] = mu * dir[0] + k * nrm[0];
            dir[1] = mu * dir[1] + k * nrm[1];
            dir[2] = mu * dir[2] + k * nrm[2];
            idx = n2;
        }
    }

    out_point[0] = pos[0]; out_point[1] = pos[1]; out_point[2] = pos[2];
    out_dir[0] = dir[0]; out_dir[1] = dir[1]; out_dir[2] = dir[2];
    *out_opl = opl;
    *out_lost = lost;
    *out_tir = tir;
}

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
/* One thread per ray -- the rays are fully independent (DESIGN.md section 6). */
extern "C" __global__ void optics_trace_kernel(const real *surf, int nsurf, real n0,
                                               const real *origins, const real *dirs, int n,
                                               real *out_point, real *out_dir, real *out_opl,
                                               int *out_lost, int *out_tir) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    optics_trace_ray(surf, nsurf, n0, origins + 3 * (long long)i, dirs + 3 * (long long)i,
                     out_point + 3 * (long long)i, out_dir + 3 * (long long)i, out_opl + i,
                     out_lost + i, out_tir + i);
}
#endif

#endif /* OPTICS_TRACE_H */
