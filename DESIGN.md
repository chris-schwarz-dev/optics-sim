# DESIGN.md — optics-sim

Brainstorm, scope, and architecture decisions, written before implementation
per `dev-commons/project_guidelines.md` sections 1 (research first) and 2
(brainstorm & scope before building). This is a living document — update it
as decisions get revisited.

## 1. What this is

A lens/optics simulator combining **real (exact) geometric ray tracing**
with **wave (Fourier) optics**, so that both real lens systems/aberrations
*and* diffraction/interference effects come out of one coherent pipeline,
rather than two disconnected toy demos. Target systems: spherical and
parabolic refracting/reflecting surfaces, common multi-element lenses, and
reflector telescopes (Newtonian, including secondary-mirror obstruction and
spider-vane diffraction spikes).

## 2. Research: standard approach (settled, not novel)

This is well-trodden ground — the architecture below is how professional
tools work, not a research question:

- **Geometric optics**: paraxial/ABCD matrix optics defines the
  aberration-free reference (first-order layout: focal length,
  magnification, image location) but *cannot* show aberrations by
  construction. Real lens design instead uses **exact sequential ray
  tracing** — trace true 3D (possibly skew) rays through each surface via
  vector Snell's law, no small-angle approximation. Spherical aberration,
  coma, astigmatism, field curvature, and distortion all appear naturally
  as the deviation between real-ray and paraxial-ray convergence; no
  separate Seidel-coefficient machinery is required to *produce* them
  (Seidel theory is useful later as an independent analytic cross-check,
  not as the primary computation). Reference: Hecht, *Optics* (5th ed.),
  chs. 5–6; Born & Wolf, *Principles of Optics*, ch. 5.
- **Chromatic aberration** falls out of the same ray tracer for free:
  trace at multiple wavelengths using a wavelength-dependent refractive
  index per glass (Sellmeier equation — see §5). No separate model needed.
- **Diffraction/interference**: ray tracing is a zero-wavelength
  approximation and structurally cannot produce it. Standard fix: compute
  the **optical path difference (OPD)** across the exit pupil (from the
  real ray trace, relative to a reference sphere centered on the paraxial
  image point), build a complex pupil function `P(x,y) = A(x,y) ·
  exp(i·k·OPD(x,y))` (amplitude zero outside the aperture and over any
  obstruction — e.g. a Newtonian's secondary mirror + spider), and
  Fourier-transform it to get the point-spread function (PSF) at the image
  plane and, via `|FFT(PSF)|`, the MTF. Scalar diffraction theory
  (Fraunhofer, single-FFT far-field form) is the standard approximation
  here and is accurate for low-to-moderate numerical aperture; full
  vectorial (Richards-Wolf) diffraction is a known, deliberately
  out-of-scope refinement for high-NA systems (see §4).
- **Existing reference implementations** to validate methodology and
  numbers against, not to depend on as libraries:
  - [rayoptics](https://github.com/mjhoptics/ray-optics) (Michael Hayford)
    — real sequential ray tracing in Python; can import Zemax `.zmx` /
    CODE V `.seq` files, useful for cross-checking a known public lens
    prescription.
  - [rayopt](https://github.com/quartiq/rayopt) — similar, alternative
    implementation to sanity-check against.
  - [prysm](https://github.com/brandondube/prysm) (Brandon Dube) —
    physical/Fourier optics (PSF/MTF from a pupil function), notably
    already supports GPU execution via CuPy, which corroborates the
    parallelization plan in §6 as an established approach, not a guess.
  - Commercial (behavior reference only, not used directly): Zemax
    OpticStudio, Synopsys CODE V.

## 3. Scope for v1

Per project decision: **ray tracing and diffraction together** from v1,
rather than staging them — the combined pipeline is what makes the project
actually useful (real systems *and* real diffraction), accepting the larger
surface area to validate up front.

v1 includes:
- Rotationally-symmetric optical systems: sequences of spherical, parabolic,
  and plane surfaces (refracting or reflecting), on a common optical axis.
- Exact 3D ray tracing (skew rays, not restricted to the meridional plane)
  — needed for off-axis aberrations (coma, astigmatism, distortion), not
  just on-axis spherical aberration.
- Multi-wavelength tracing via Sellmeier dispersion → chromatic aberration
  (longitudinal and lateral).
- OPD → pupil function → FFT → PSF/MTF pipeline, including support for a
  central obstruction and spider vanes (Newtonian secondary + supports).
- A small library of named example systems: plano-convex singlet, an
  achromatic doublet, a parabolic-mirror Newtonian telescope.
- Spot diagrams (transverse ray-fan plots) as the direct geometric
  aberration visualization, alongside the PSF/MTF from wave optics.

## 4. Explicit limitations (v1, decided on purpose)

- **Scalar diffraction only** — no vectorial (polarization-dependent)
  diffraction. Valid for NA well below ~0.7; stated up front rather than
  discovered later. (Hecht ch. 10; Born & Wolf ch. 8 for where scalar
  theory breaks down.)
- **No coatings / thin-film effects** (anti-reflection coatings,
  Fabry-Pérot etalons) — surfaces are treated as ideal single-interface
  refractors/reflectors with a fixed (or zero) Fresnel-loss model at most.
- **No polarization tracking.**
- **No tolerancing / manufacturing-error modeling** (decenter, tilt,
  surface irregularity beyond what's explicitly modeled) — only the
  as-designed prescription.
- **Sequential systems only** — no non-sequential ray tracing (stray
  light, ghosting between arbitrary surfaces). Reasonable for the target
  systems (lenses, single reflector telescopes); would matter for e.g.
  multi-mirror stray-light analysis, which is out of scope.
- **Validated on specific test cases, not general-purpose CAD-grade
  robustness** — this will not handle arbitrary freeform prescriptions or
  match OpticStudio's numerical robustness across edge cases. Matching a
  mature tool's behavior on well-chosen test cases is the actual goal, not
  matching its full scope (guidelines §8).

## 5. Open / uncertain items (flagged, not guessed at)

- Exact Sellmeier coefficients (B1-3, C1-3) per glass type will be pulled
  directly from [refractiveindex.info](https://refractiveindex.info/) at
  implementation time (SCHOTT catalog data) rather than hardcoded from
  memory here — the general form of the equation is settled, the specific
  numeric coefficients per glass are a lookup, not something to recall
  approximately.
- Anti-aliasing / sampling requirements for the pupil-function FFT (pixel
  scale vs. desired PSF field of view, zero-padding factor) need to be
  derived from the wavelength/aperture/focal-length combination at
  implementation time (standard Fourier-optics sampling theorem, e.g.
  Goodman, *Introduction to Fourier Optics*, ch. 5) — not fixed yet.

## 6. Performance & parallelization plan

- **Ray tracing**: O(rays × surfaces), each ray independent — embarrassingly
  parallel, one thread per ray, same shape as the black_hole geodesic
  marcher but cheaper per step (closed-form conic-surface intersection,
  no ODE integration).
- **Wave propagation**: dominated by FFT cost, O(N² log N) per 2D
  transform at N×N pupil sampling — GPU-native via cuFFT; pupil-function
  construction (applying OPD + aperture/obstruction mask) is pointwise
  parallel.
- Both stages are recognized shared-infrastructure categories in
  `dev-commons/project_list.md` ("ray-marching/BVH traversal", "FFT and
  reduction primitives") — this project is a natural first user of the
  FFT primitive that DFT, spectral Navier-Stokes, and the quantum
  simulator will also eventually want.

## 7. Stack plan

Per project decision, following the same incremental path as
navier-stokes (`cpu/` reference before the GPU build):

- **Phase 1 (this repo, now)**: Python + NumPy/SciPy. Validate correctness
  against known closed-form results (§8) before any performance work.
  `cuda/` exists as a placeholder for phase 2 and is intentionally empty.
- **Phase 2 (later, once phase 1 is validated)**: port the ray-tracing
  kernel and FFT-based propagation to CUDA/C++, reusing patterns from
  black_hole (per-ray kernel launch) and cuFFT for propagation.

## 7a. Implementation status (v1 core + first extension round: done)

All of section 8's validation targets pass (`python/tests/`, 43 tests, see
the README for what each checks). Things found during implementation rather
than assumed correct up front:

- **A real sign bug** (v1): `newtonian_telescope` initially used a lens's
  radius sign for the primary mirror, so rays converged behind the mirror.
  The exact ray tracer caught it immediately; a paraxial-only treatment
  would not have. See `systems.py`.
- **Wavefront reference is now a true reference sphere** (was a flat plane).
  `wavefront.compute_wavefront` finds the image point as the least-squares
  focus of a tiny ring of near-chief rays, centers a sphere on it, and
  measures OPD from an incoming plane wave. The sphere radius only enters at
  second order (shown analytically in `wavefront.py` and checked in
  `test_wavefront.py`: R x2 or /2 moves the RMS by < 5% even for the badly
  aberrated f/5 singlet).
- **The OPD map is genuinely 2D and valid at any field angle.** Exit-pupil
  coordinates are the rays' positions on the reference sphere, so pupil
  distortion, mirror reflection and a folded beam are handled; `to_grid`
  resamples onto the regular grid the FFT needs.
- **Quantitative off-axis checks that do not trust the code under test:**
  the traced parabola comet length equals the third-order Seidel result
  3*theta/(16 N^2) * f to ~1%; the FFT PSF centroid equals the
  exit-pupil-averaged geometric ray offset to <1% (this pins the sign,
  orientation and mm scale of the whole OPD -> PSF mapping). A first version
  of that comparison disagreed by 3% -- not a bug: the PSF weights rays by
  *exit*-pupil area, the naive geometric mean by *entrance*-pupil area (pupil
  distortion of the paraboloid); weighting consistently made them agree.
- **Cross-checked against another tracer.** `rayoptics` (an independent
  sequential tracer, using SCHOTT glass data) reproduces our axis crossings for
  the N-BK7 singlet and the N-BK7/N-F2 doublet to ~1e-6 mm at three
  wavelengths and five heights (`test_crosscheck_rayoptics.py`; reference
  numbers pinned in the test so it runs without rayoptics installed).
- **Tilt/decenter exist** (`surfaces.py`), so the Newtonian is a real folded
  telescope (45-degree elliptical flat secondary, projected radius = the
  obstruction). Folded and unfolded telescopes have identical aberrations
  (flat mirror = path-length neutral), which is a test. The secondary
  vignettes real rays at larger field angles (also a test). Obstruction and
  spider vanes remain *masks* on the exit pupil, not traced shadows.
- **A float32 bug found by the GPU port.** The textbook quadratic root
  formula cancels catastrophically for near-parabolic hits in single
  precision (0.16 mm error on a Newtonian mirror hit). Both tracers now use
  the stable form (q = -(B + sign(B) sqrt(disc))/2; roots q/A and C/q).
- The Airy-pattern test's tolerance (6%) is a confirmed *binning*
  artifact of the radial profile, not physics (see `test_diffraction.py`).

Done in this round: true reference sphere, 2D off-axis OPD, tilt/decenter,
folded Newtonian, achromatic doublet (second glass N-F2 + N-SF5 + F2 added
from refractiveindex.info with sources), MTF (analytic cutoff/curve match,
obstruction and aberration effects), rayoptics cross-check, and the phase 2
port (section 7b).

Not done: see section 10 (progressive lenses, near-field propagation,
non-sequential, vectorial) -- all deliberately outside the current scope.

### Second extension round (2026-10-10): propagation, stop, finite conjugates

- **`propagation.angular_spectrum`**: exact scalar propagation with the
  Matsushima-Shimobaba band limit. Validated against Gaussian-beam w(z) (1%),
  Fresnel-zone on-axis intensity, the Poisson spot (0.9202 vs the finite-window
  closed form 0.9187), the exact Talbot distance (self-image to 1e-6, half-period
  shift at z_T/2), and energy conservation. Through-focus uses the exact
  spherical-wave path change delta*cos(alpha) instead of a paraxial defocus term;
  the axial intensity of a perfect f/5 mirror matches sinc^2(u/4) to 0.02.
- **Aperture stop anywhere** (`OpticalSystem.stop_index`, pass-through
  elements): Newton ray aiming (finite-difference 2x2 Jacobian, all rays at
  once) puts rays on requested stop points to ~1e-8 mm, collimated or from a
  point object.
- **Finite object distance**: rays leave the object point, so the spherical
  incoming wavefront needs no reference correction. Image distance agrees
  with rayoptics (148.0221 mm); a spherical mirror images its center of
  curvature with zero OPD, and object -> infinity reproduces the collimated
  case (focus shift f^2/x). Known limit: beyond ~1e6 focal lengths the aiming
  slopes hit float noise (use `object_distance=None`).
- The GPU kernel gained the pass-through kind (stop surfaces), covered by
  the GPU port tests.

### Third extension round (2026-10-10): freeform surfaces, as-worn power

- **Freeform surfaces** (`surfaces.SagSurface`, `PolynomialSurface`,
  `GridSurface`): vectorized Newton intersection on the ray parameter; they
  reproduce spheres/parabolas to ~1e-12. Not in the GPU kernel.
- **`ophthalmic.local_power`**: rotates the lens about the eye's center of
  rotation (equivalent to rotating the eye), aims rays through a 1.5 mm
  pupil patch, and fits the wavefront curvature matrix from the ray directions
  at the pupil. Validated against two independent references: the paraxial
  pupil-plane vergence 1/(BFL - d) at primary gaze, and **Coddington's
  equations** along the chief ray at 10-30 degrees gaze and at a finite object
  distance -- agreement 1e-4 to 4e-4 D. Two bugs found on the way: the first
  Jacobian fit ignored that the lens deflects the chief ray, so the pupil
  plane is oblique to the wavefront (fixed by projecting onto the plane
  perpendicular to the chief ray; the error was 0.05 D tangential at 30 degrees).
- **Progressive surface** (`progressive_surface`, `progressive_lens`): a
  simplified construction sag = Z(y) + c(y) x^2 / 2 with a quintic power
  profile. Along the meridian it is umbilic; laterally it has exactly the
  Minkwitz astigmatism 2|c'(y) x|, which a test checks against finite-difference
  Hessians. The back surface radius is solved by the ray tracer for the
  requested distance power. The as-worn maps (assets/progressive_lens_maps.png)
  show the characteristic hourglass: clean corridor, astigmatism lobes
  beside the progression zone, ~+2 D addition (plus vertex-distance and
  oblique effects) in the near zone. **This is an evaluation tool and a
  teaching surface, not an optimized commercial design**: its peak unwanted
  astigmatism (~7 D at the periphery) is far worse than a real product's,
  because nothing balances it.

## 7b. Phase 2: native / CUDA port (done for the ray tracer and the FFT)

`cuda/optics_trace.h` is one C++ source compiled three ways: as host code
(`cuda/optics_trace_cli.cpp`, built with g++), by nvcc (`optics_trace.cu`;
**not built here -- no nvcc/MSVC on this machine**), and at run time by NVRTC
through CuPy (`python/optics/gpu.py`) which *is* run on the machine's
RTX 3050 Ti. Verified against the NumPy tracer on five systems (refracting,
dispersive, tilted/decentered, mirror, folded with vignetting): C++ and GPU
double precision agree to 1e-9 (observed 3e-13 mm); single precision to
~1.5e-4 mm. cuFFT PSF equals the NumPy PSF to 1e-12. Measured on 2M rays
(`scripts/gpu_benchmark.py`): ~12x over vectorized NumPy including transfers.
What is *not* ported: wavefront assembly (sphere intersection, resampling) and
the masks stay in NumPy -- they are not the bottleneck.

## 8. Validation targets

- **Diffraction-limited circular aperture → Airy pattern.** Closed-form:
  intensity `I(θ) = I₀ [2·J₁(x)/x]²` with `x = k·a·sin(θ)` (`a` = aperture
  radius, `J₁` = first-order Bessel function). First dark ring at
  `sin(θ) ≈ 1.22·λ/D`. (Hecht §10.2.5; Born & Wolf §8.5.) This validates
  the FFT/pupil-function machinery independent of any lens.
- **Rayleigh criterion** (`θ_min ≈ 1.22·λ/D`) — resolution check on the
  above.
- **Central obstruction / spider diffraction pattern** — an annular pupil
  (obstruction ratio matching a real Newtonian's secondary) should show
  the known effect of increased energy in the diffraction rings, and
  spider vanes should produce diffraction spikes perpendicular to each
  vane — qualitative shape-of-result checks against published amateur-
  telescope PSF examples, not just "it compiles."
- **Known singlet lens spherical aberration** — trace a simple
  plano-convex singlet at a known f-number and compare longitudinal
  spherical aberration (LSA) against a textbook worked example (Hecht ch.
  6 problems, or a `rayoptics`/`rayopt` run of the identical prescription)
  rather than an internally-invented "expected" number.
- **Parabolic mirror on-axis vs. off-axis** — a parabola should show zero
  on-axis spherical aberration (its defining property) and visible coma
  growing with field angle off-axis — both a sanity check on the ray
  tracer and a real property of Newtonian telescopes worth demonstrating.

## 9. Architecture sketch (interfaces, not implementation)

See `python/optics/` module stubs for the actual interface breakdown:
`surfaces.py` (surface geometry + intersection), `materials.py` (glass
dispersion), `raytrace.py` (sequential tracer), `systems.py` (named
example systems), `wavefront.py` (OPD extraction), `diffraction.py`
(pupil function → PSF/MTF).

## 10. What it can and cannot simulate; how to organize growth

Written 2026-10-10 in answer to: progressive lenses (Gleitsichtbrillen)?
telescopes? near field vs far field? separate kinds of simulation?

### 10.1 Capability matrix

| Application | Today | What is missing |
|---|---|---|
| Single lenses, doublets, reflectors (Newtonian incl. fold, obstruction, spider) | yes: spots, wavefront, PSF, MTF, coma, chromatic focal shift | -- |
| Other telescopes: refractor yes; Cassegrain (conic secondary, `ConicSurface` exists) nearly; Schmidt-Cassegrain, Maksutov | partial | aspheric polynomial terms (Schmidt plate), meniscus elements are fine; traced (not masked) baffles |
| Eyepieces / afocal systems | no | stop placement away from surface 1, afocal (angular) wavefront output, finite-field pupil sampling |
| Camera lenses (multi-element, stop inside) | mostly (stop + ray aiming, finite conjugates exist) | field sampling grids, polychromatic PSF/MTF |
| **Progressive lenses (Gleitsichtbrillen)** | evaluation of a given freeform surface: as-worn sphere/cylinder maps (`ophthalmic.py`) | optical eye model + retinal PSF, torsion/TABO axis, design optimization (10.2 items 3-4) |
| Near-field / Fresnel / Talbot / beam propagation | yes (`propagation.py`, added 2026-10-10) | hybrid ray-wavefront -> near plane hand-off (see 10.3) |
| Stray light, ghosts | no | non-sequential engine (different algorithm) |
| Polarization, coatings, vectorial high-NA | no | deliberately out of scope (section 4) |

### 10.2 Progressive lenses

The pieces that exist and carry over unchanged: exact 3D tracing, dispersion
(Sellmeier; ophthalmic indices 1.5-1.9), tilt/decenter (pantoscopic tilt, wrap
angle, vertex distance), wavefront -> PSF/MTF per gaze direction. What a
progressive needs that is not there:

1. **Freeform surface**: sag z(x, y) with continuously varying curvature (XY
   polynomial, B-spline or gridded map). The conic quadratic does not apply;
   intersection becomes a vectorized Newton iteration on the ray parameter,
   normals from the sag gradient. Moderate work, well-contained
   (`surfaces.FreeformSurface`).
2. **Eye as the stop, finite object distance**: wearers look through the lens
   with a 3-4 mm pupil that rotates about the eye's center of rotation, at
   objects 0.4 m - infinity. Today the entrance pupil is the first surface's
   aperture and the object is at infinity. Needs: pupil/stop at the eye,
   spherical-wave (point-object) ray launching, an eye model (Navarro / Liou-
   Brennan) with accommodation, retina as image surface.
3. **The metrics people actually look at**: power error and astigmatism maps
   over gaze angle vs. the prescription (sphere, cylinder, axis, addition).
   These come from the second derivatives of the wavefront at the eye pupil
   (defocus + astigmatism terms) -- a different read-out of the same
   wavefront machinery, not new physics.
4. **Design vs. evaluation**: evaluating a *given* progressive surface (a
   sag map) is the feasible near-term goal. *Designing* one (corridor
   length, inset, minimizing unwanted astigmatism) is an optimization problem
   with real research behind it (needs a differentiable or at least fast
   forward model, which the GPU tracer helps with).

Natural payoff: a through-the-lens vision simulator (spatially varying PSF
convolved with a scene) once 1-3 exist.

### 10.3 Near field vs. far field

Status: the angular-spectrum propagator described below is now implemented
(`propagation.py`); the paragraph states what `diffraction.py` alone does.
Be precise about what is computed there. `diffraction.py` evaluates the
**field at the focus** as the Fraunhofer transform of the aberrated exit
pupil: this is the *far-field* (focal-plane) pattern, exact within scalar
theory for the image-forming plane, and it is what PSF/MTF need. It does
**not** propagate light over a finite distance, so it cannot show:
through-focus behavior (beyond adding a defocus term to the OPD, which is only
a paraxial approximation), Fresnel/near-field diffraction (an aperture, edge
or dust particle at a small Fresnel number), the Talbot effect, Poisson spot,
Gaussian-beam/laser propagation, or the shadow of baffles/spider on a nearby
surface.

The standard fix is a single **angular-spectrum propagator** (FFT, exact
scalar propagation with no paraxial approximation):

    U_z = IFFT[ FFT(U_0) * exp(i z sqrt(k^2 - kx^2 - ky^2)) ]

with band-limiting for large z; Fresnel and Fraunhofer are its limits. One
module (`propagation.py`) then covers near field, far field and through-focus,
and the ray-traced wavefront feeds it as the starting field. Validation
targets that do not depend on the code: on-axis intensity behind a circular
aperture I/I0 = 4 sin^2(pi a^2 / (2 lambda z)) (Fresnel zone oscillations),
Poisson spot behind an opaque disc, Talbot distance 2 d^2 / lambda for a
grating, Gaussian-beam width evolution w(z). Cheap (reuses the FFT/GPU
path) and the most valuable next step for the wave-optics half.

### 10.4 Separate the physics engines, not the applications

Recommendation: keep one repo and one core, split by **physical model**, and
put applications on top as thin scenario layers.

- *Engines* (algorithms that genuinely differ -- keep apart): sequential
  geometric tracer (today) | non-sequential tracer for stray light and ghosts
  (BVH, many surfaces, different data flow) | scalar wave propagation (today's
  FFT stage + the angular-spectrum propagator) | vectorial/polarization
  (Jones/thin-film; heavier, only if needed) | compute backends (NumPy, CUDA).
- *Applications* (same engines, different set-up, stops, objects and metrics):
  `telescope` (Newtonian, Cassegrain, eyepieces; afocal outputs),
  `ophthalmic` (freeform surfaces, eye model, power/astigmatism maps),
  `imaging` (camera lenses, field/through-focus MTF). These become modules
  or subpackages of `optics/` rather than separate projects, because they
  share surfaces, materials, tracing, wavefront and the GPU kernel, and a
  fix to any of those (such as the float32 root bug above) should help all.

The existing separation of `surfaces / materials / raytrace / wavefront /
diffraction / systems` already follows this; the next structural change
would be moving the named example systems into an `apps/` (or `systems/`)
package as the application layers grow.

## 11. Camera-lens layer (`optics.imaging`) and desktop app (2026-11-14)

Goal: interactive simulations of real camera lenses: Micro Four Thirds
9 mm f/1.7, 12-100 f/4 and 40-150 f/2.8. Zoom, focus and aperture are live
controls, and the outputs cover first-order optics, geometric aberrations,
diffraction PSF/MTF and image simulation. This follows the §10.4 plan of an
application layer on top of the physics engine.

**Modules** (`python/optics/imaging/`)

| Module | Role |
|---|---|
| `prescription.py` | `Lens` loads JSON in patent layout (surfaces, variable gaps, zoom table). `LensState(zoom, distance, F#)` becomes a `LensConfig` with an `OpticalSystem`, a fixed sensor plane and first-order data. Zoom gaps use PCHIP in log(EFL). Focus solves the focus-group movement so the paraxial image lands on the sensor; this also acts as the zoom-tracking cam. Aperture sets the stop radius from the infinity F-number. |
| `paraxial.py` | ynu trace: EFL, BFL, FFL, principal planes, entrance and exit pupils (the stop imaged through the front and rear groups), F#, working F#, magnification. |
| `rays.py` | Fields given by sensor image height (secant solve on the real chief ray). Stop-normalized pupil coordinates. Aiming starts from the paraxial entrance pupil, which matters for retrofocus lenses. |
| `analysis.py` | Spot diagrams, ray fans, field curves (real-ray Coddington), distortion, lateral and longitudinal colour, relative illumination, wavefronts on the sensor plane, polychromatic PSF resampled onto the sensor, MTF (field, through-focus, optional pixel aperture). |
| `image_sim.py` | Scene goes through distortion remap, per-channel polychromatic PSFs at a few radii (rotated, bilinearly blended between tiles), then relative illumination. Gives a full-sensor preview plus native-pitch crops. |
| `layout.py` | Cross-section with true asphere profiles and aimed ray bundles. |
| `design.py` | Stand-in lens design: thin-lens zoom layout, thick-group conversion, a multi-configuration damped-least-squares optimizer on real rays, and clear-aperture sizing. |

Engine additions:
- `surfaces.EvenAsphereSurface`
- `materials.ModelGlass`, a Conrady fit to nd/vd/P_gF, about 5-30x closer to Sellmeier than a 3-term Cauchy over the g-C range
- `compute_wavefront(..., image_plane_z=)`, which references the wave to a fixed detector
- `_compute(launch=)`, which reuses aimed rays across wavelengths

**Lens data.** The production prescriptions are not public. Patent numerical
examples are the standard proxy, but they could not be fetched automatically
(the patent sites need JavaScript or block bots). The shipped lenses are
therefore stand-in designs made here to each lens's published spec; see
`data/lenses/README.md`. Patent data drops into the same JSON format.

**Validation** (`tests/test_asphere.py`, `test_paraxial.py`, `test_imaging.py`)
- Asphere sag and gradient match the closed form and finite differences. Intersections match an independent XY-polynomial surface to 1e-9 mm.
- Paraxial EFL and BFL match the thick-lens formula, Newton's equation `x x' = -f^2` and a real near-axis ray. The entrance pupil matches the stop imaged backwards through a reversed front group.
- ModelGlass matches SCHOTT Sellmeier data to <= 8e-5 over 436-656 nm (dense flint), and to 5e-6 for crown glass.
- Focus: the paraxial image lands on the sensor for every state. Aimed rays hit the requested stop points to 1e-7 mm.
- On-axis MTF at f/16 is within 0.02 of the closed-form diffraction-limited MTF.
- Relative illumination agrees with a Monte Carlo irradiance count (uniform Lambertian sky, flux counted in a sensor box) to about 0.3%, and with cos^4 for a stop at a thin lens.
- A uniform scene renders as the relative illumination only. PSF tables are normalized.

**Bugs found while building this** (each now has a regression test)
1. **Far-sheet intersection** (`surfaces._conic_intersect_local` and the CUDA/C++ kernel). The nearest forward root inside the clear aperture can lie on the *far* sheet of a sphere when a ray starts more than 2|R| in front of a surface concave toward it. That happened with long zoom gaps and the provisional unbounded apertures of the design stage. Fix: accept only roots with `c z >= 0` and `(1+k) c z <= 1`. The tolerance is 1e-6, because a 1e-12 tolerance rejected vertex hits of rays launched 1e6 mm away. The C++/CUDA port test had kept passing only because both implementations shared the bug.
2. **Relative-illumination cone.** Taking the cone from the rays' own final directions is wrong where the field is curved: those rays converge on an image point off the sensor, which gave RI above 1 for a singlet. The cone must run from the exit pupil to the sensor point. This was caught by comparing with the Monte Carlo flux count.
3. **PSF window truncation.** A fixed 64 um PSF window cut off the tails of an f/16 PSF and lifted the low-frequency MTF by 0.02. PSF sampling now scales with lambda*N.

**Design lessons (stand-ins).** Three things were needed beyond focal lengths and back focus:
- The thin-lens zoom layout must limit bundle sizes. Unconstrained, the 12-100's entrance pupil sat 405 mm behind the front element at tele.
- The merit function must use the real (aimed) pupil, not the paraxial one. Wide-angle pupils grow off-axis, and the paraxial pupil hid badly aberrated rim rays.
- The merit needs enough fields (7). With only 4, field curvature oscillated between the sample fields.

**App** (`python/lensapp`, `python -m lensapp`). Built on Qt via qtpy, using PyQt5 on Anaconda-based Pythons. PySide6 6.12 needs MSVC runtime 14.4x, while Anaconda's python.exe loads 14.27. Sliders update the layout and first-order readout live. The aberration and PSF/MTF tabs recompute in a worker thread after the controls settle; stale results are dropped. The image-simulation tab renders on demand.
