# optics-sim

Lens and telescope optics simulator combining exact geometric ray tracing
with Fourier-optics diffraction, so real lens systems/aberrations and real
diffraction/interference effects come from one pipeline. See
[DESIGN.md](DESIGN.md) for the full brainstorm, research references, scope
decisions, and (section 10) what it can and cannot simulate yet — this file is
the quick-reference summary.

## What it does and why

Traces real (non-paraxial) 3D rays through spherical/parabolic/conic
lens/mirror systems — including tilted and decentered surfaces — to get spot
diagrams and aberrations (spherical, coma, astigmatism, chromatic), then
extracts the wavefront error across the exit pupil on a true reference sphere
and Fourier-transforms it to get the diffraction PSF and MTF, including central
obstructions and spider vanes for reflector telescopes. The two halves share
one pipeline (ray trace → OPD → pupil function → FFT), which is also how
professional lens design tools work. The ray tracer and the FFT also run on
the GPU (CUDA kernel, cuFFT).

## Scope and known limitations

Rotationally-symmetric prescriptions (spheres/parabolas/conics/planes) with
optional per-surface tilt and decenter; exact 3D (skew) rays; multi-wavelength
dispersion; point objects at infinity or at finite distance, any field angle;
an aperture stop anywhere in the system (iterative ray aiming); the full
ray-trace → diffraction pipeline, plus near-field / Fresnel / through-focus
propagation (angular spectrum).

Spectacle lenses: freeform (polynomial / gridded-sag) surfaces, a simplified
progressive-addition surface, and as-worn sphere/cylinder maps over gaze
direction (`ophthalmic.py`). The eye is modeled geometrically (pupil, center of
rotation), not optically.

Not supported (DESIGN.md sections 4 and 10): an optical eye model (retina,
accommodation), optimized/commercial progressive designs, freeform surfaces on
the GPU, non-sequential stray-light tracing, vectorial /
polarization effects, coatings, tolerancing beyond explicit tilt/decenter.
Obstructions (a Newtonian's secondary shadow, spider vanes) are pupil masks,
not traced shadows. This targets specific validated cases, not CAD-grade
robustness.

## Structure

```
DESIGN.md                research, scope, architecture, validation, roadmap
python/
  optics/
    surfaces.py           conic/plane + freeform (polynomial, gridded) surfaces, tilt, decenter (vectorized)
    materials.py          glass dispersion (Sellmeier)
    raytrace.py           sequential 3D tracer (Snell's law, vectorized over rays)
    wavefront.py          OPD on a true reference sphere, 2D, any field angle
    diffraction.py        pupil function -> FFT -> PSF / MTF, masks, analytic references
    ophthalmic.py         as-worn lens power over gaze, progressive surface/lens builder
    propagation.py        angular-spectrum propagation (near/far field), through-focus PSF
    systems.py            singlet, achromatic doublet, folded Newtonian
    gpu.py                CuPy/NVRTC GPU tracer, cuFFT PSF, native exchange format
  tests/                  43 validation tests
  scripts/                demos: spot, PSF, Newtonian, MTF, chromatic, GPU benchmark
data/glass_catalog/      Sellmeier coefficients (N-BK7, N-F2, F2, N-SF5) with sources
cuda/                    optics_trace.h: one C++ source = host build + CUDA kernel
assets/                  demo output images
```

## Key design decisions with tradeoffs

- **Exact ray tracing, not paraxial + Seidel coefficients** — more work up
  front, but aberrations are a consequence of correct geometry. Seidel theory
  is used as an *independent cross-check* (the parabola's coma matches
  3θ/(16N²)·f to ~1%).
- **Scalar diffraction (Fraunhofer/FFT), not vectorial** — standard for NA well
  below ~0.7 (all target systems); trades accuracy at high NA we do not need.
- **True reference sphere, exit-pupil resampling** — the wavefront is measured
  against a sphere centered on the image point, in exit-pupil coordinates, so
  pupil distortion, fold mirrors and vignetting need no special cases.
- **Python first, CUDA second** — physics validated on the CPU before the GPU
  port; the GPU kernel is the same source as the C++ reference and is tested
  against the NumPy tracer.
- **Obstructions as masks** — simple and exact for the diffraction stage, at
  the cost of not tracing the secondary's actual shadow.

## How to validate/reproduce

```sh
cd python
python -m venv .venv && .venv/Scripts/pip install -e ".[dev]"    # Linux/macOS: .venv/bin/pip
.venv/Scripts/python -m pytest -v                                   # 67 tests
# optional extras: GPU tests / benchmark, live rayoptics cross-check
.venv/Scripts/pip install "cupy-cuda12x[ctk]" rayoptics
```

Tests skip cleanly when their optional toolchain is missing (g++ for the C++
build, CuPy + a CUDA device for the GPU tests, rayoptics for the live
cross-check). All 67 ran (none skipped) on the development machine
(RTX 3050 Ti, g++ 13.2 via MSYS2).

| Test file | What it validates against |
|---|---|
| `test_materials.py` | N-BK7 Sellmeier reproduces published nd; normal dispersion |
| `test_raytrace.py` | self-consistent paraxial focus; singlet marginal ray focuses short; blue short of red; parabola has zero on-axis spherical aberration and growing off-axis blur |
| `test_crosscheck_rayoptics.py` | singlet and doublet axis crossings vs. the independent `rayoptics` tracer (~1e-6 mm), 3 wavelengths × several heights |
| `test_doublet.py` | traced EFL = requested f; F–C focal shift ≥20× smaller than the singlet; diffraction-limited at f/10 |
| `test_wavefront.py` | zero on-axis parabola OPD; image NA = 1/(2F#); **Seidel coma 3θ/(16N²)·f**; FFT PSF centroid = geometric ray centroid; reference-radius insensitivity; pupil area |
| `test_tilt_decenter.py` | 45° flat folds the beam; mirror tilt deviates 2α; decenter = pure translation; tilt breaks y- but preserves x-symmetry; folded Newtonian focus/chief ray; fold leaves aberrations unchanged; secondary vignettes at large field |
| `test_propagation.py` | angular spectrum vs. Gaussian-beam w(z), Fresnel zones behind a circular aperture, Poisson spot, exact Talbot distance, energy conservation; through-focus axial intensity vs. sinc²(u/4) |
| `test_stop_finite.py` | aiming hits stop points to 1e-7 mm; on-axis aberration independent of stop position, off-axis not; finite-object image distance vs. `rayoptics`; Newton's x' = f²/x limit; spherical mirror images its center of curvature with zero aberration |
| `test_ophthalmic.py` | freeform = conics to 1e-12; polynomial gradients; progressive surface power profile and **Minkwitz astigmatism** (2\|c'(y)x\|); central as-worn power = paraxial 1/(BFL−d); **oblique and finite-distance power vs. Coddington's equations** (4e-4 D at 30°); mirror symmetry; addition and unwanted astigmatism of the progressive vs. a spherical reference |
| `test_diffraction.py` | Airy pattern, Rayleigh criterion, obstruction moves energy into rings |
| `test_mtf.py` | MTF(0)=1, **analytic circular-aperture MTF** to 0.02, cutoff 1/(λF#), obstruction lowers mid-frequency contrast, singlet vs doublet, coma splits the two axes |
| `test_gpu_port.py` | C++ and CUDA (double) tracers = NumPy to 1e-9 on 5 systems; float32 close; cuFFT PSF = NumPy PSF |

Demos (`python/scripts/`, write PNGs to `assets/`): `spot_diagram.py`,
`progressive_demo.py` (as-worn sphere/astigmatism maps of a +3.0/+2.0 D progressive), `propagation_demo.py` (Fresnel → Fraunhofer, through-focus), `psf_demo.py` (singlet PSF vs Airy), `newtonian_demo.py` (rings, spider
spikes, coma through the folded path), `mtf_demo.py`, `chromatic_demo.py`
(singlet vs doublet ray fans), `gpu_benchmark.py` (~12× over NumPy on 2M
rays, ~16× for the 2048² FFT, on the dev laptop GPU).

## Open questions / next steps

Full discussion in DESIGN.md section 10. Done since the first roadmap:
angular-spectrum propagation, aperture stop with ray aiming, finite object
distance, freeform surfaces, as-worn power maps for progressive lenses. Next:

1. **Optical eye model** (Navarro / Liou-Brennan, accommodation) behind the
   lens: retinal PSF per gaze direction and a through-the-lens vision
   simulation; astigmatism-axis (TABO) convention and torsion.
2. **Progressive design, not just evaluation**: an optimizer on the freeform
   sag (balance unwanted astigmatism vs. corridor length/width) using the fast
   forward model; compare against commercial-style target maps.
3. Aspheric polynomial terms (Schmidt plate, aspheric lenses), traced baffles
   instead of pupil masks, polychromatic PSF/MTF, afocal output for eyepieces.
4. Hybrid ray -> wave propagation to a near plane (feeding the traced wavefront
   to `angular_spectrum`), e.g. dust/baffle shadows near the focus.
5. Freeform surfaces in the GPU kernel; build `optics_trace.cu` with nvcc
   (not possible on the dev machine, which has no nvcc/MSVC — the same source
   runs through NVRTC instead).
