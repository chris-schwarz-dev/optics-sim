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

## 7a. Implementation status (v1 core: done)

All of section 8's validation targets pass (`python/tests/`, 12 tests).
Notable things found during implementation rather than assumed correct
up front:

- **A real sign bug**, not a test artifact: `newtonian_telescope`
  initially used the same radius sign convention as a lens's first
  surface (positive R, convex toward -z / toward the incoming beam).
  For a *mirror* facing the incoming beam, the correct shape is concave
  toward -z, i.e. the opposite sign under this module's convention. The
  exact ray tracer caught this immediately (rays converged behind the
  mirror, on its far/convex side, instead of in front of it) — exactly
  the kind of error exact ray tracing is supposed to catch and a
  paraxial-only treatment would not have surfaced. Fixed in
  `systems.py`; see its docstring.
- **wavefront.py's reference "sphere" is actually a flat plane** at the
  paraxial focus, not a true sphere centered on the exit pupil — a
  deliberate v1 simplification (documented in wavefront.py), valid for
  the slow (f/5), on-axis, rotationally-symmetric cases validated here.
  Revisit before trusting OPD quantitatively for fast or off-axis systems.
- The 2D pupil OPD map is built by **revolving the 1D on-axis radial
  profile** — correct only because on-axis aberrations in a rotationally
  symmetric system are themselves rotationally symmetric (pure spherical
  + defocus, no coma/astigmatism on-axis). Off-axis OPD maps would need
  genuine 2D (meridional + sagittal) ray fans, not attempted.
- The Airy-pattern shape-matching test's tolerance (6%, not tighter) is
  explained by a confirmed *discretization* artifact (radial-profile
  binning bias near the steep part of the curve, shown to shrink as
  resolution increases) — not a physics error. See
  `python/tests/test_diffraction.py` for the measured numbers at
  different resolutions.
- End-to-end demos (`python/scripts/`) produce visually sane results:
  the singlet's aberrated PSF is visibly broader than the diffraction-
  limited case, its spot diagram shows the textbook S-curve signature of
  spherical aberration, and the Newtonian's obstructed+spider pupil
  produces the expected 4-point diffraction spikes and ring-brightening.

Not yet done: `achromatic_doublet` (needs a second glass's verified
Sellmeier coefficients), a true reference-sphere OPD calculation, and the
CUDA port (`cuda/`, phase 2).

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
