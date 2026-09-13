# optics-sim

Lens and telescope optics simulator combining exact geometric ray tracing
with Fourier-optics diffraction, so real lens systems/aberrations and real
diffraction/interference effects come from one pipeline. See
[DESIGN.md](DESIGN.md) for the full brainstorm, research references, and
scope decisions — this file is the quick-reference summary.

## What it does and why

Traces real (non-paraxial) 3D rays through spherical/parabolic
lens/mirror systems to get spot diagrams and aberrations (spherical, coma,
astigmatism, chromatic), then extracts the wavefront error across the exit
pupil and Fourier-transforms it to get the diffraction-limited point-spread
function (PSF) and MTF — including central obstructions and spider vanes
for reflector telescopes like a Newtonian. The two halves share one
pipeline (ray trace → OPD → pupil function → FFT) rather than being
separate toy demos, which is also how professional lens design tools work.

## Scope and known limitations

v1 scope: rotationally-symmetric systems (spheres/parabolas/planes),
exact 3D (skew) ray tracing, multi-wavelength dispersion for chromatic
aberration, and the full ray-trace → diffraction pipeline together.

Deliberately out of scope for now (see DESIGN.md section 4 for the full
list and reasoning): vectorial/polarization-dependent diffraction, thin-film
coatings, tolerancing/manufacturing-error modeling, and non-sequential
(stray-light) ray tracing. This targets specific validated test cases, not
general-purpose CAD-grade robustness (DESIGN.md section 8 lists exactly
what's validated against what).

## Structure

```
DESIGN.md                research, scope, architecture, validation targets
python/                  phase 1: NumPy/SciPy prototype (current focus)
  optics/
    surfaces.py           surface geometry + exact ray intersection
    materials.py           glass dispersion (Sellmeier equation)
    raytrace.py            sequential ray tracer (Snell's law, no paraxial approx.)
    wavefront.py           OPD extraction across the exit pupil
    diffraction.py         pupil function -> FFT -> PSF/MTF
    systems.py             named example systems (singlet, doublet, Newtonian)
  tests/                  validation tests (see DESIGN.md section 8)
  scripts/                demo scripts (spot diagrams, PSF, full Newtonian)
data/glass_catalog/      Sellmeier coefficients, sourced from refractiveindex.info
cuda/                    phase 2 placeholder: CUDA/C++ port (not started)
```

## Key design decisions with tradeoffs

- **Exact ray tracing, not paraxial + Seidel coefficients** — more
  implementation work up front, but aberrations come out as a natural
  consequence of correct geometry rather than a separate perturbative
  model that has to be independently validated. Seidel theory remains
  available later purely as an analytic cross-check.
- **Scalar diffraction (Fraunhofer/FFT), not vectorial** — much simpler
  and standard for NA well below ~0.7 (every target system here qualifies);
  trades away accuracy at high NA that isn't needed for any planned system.
- **Python first, CUDA later** — matches the navier-stokes precedent
  (`cpu/` reference before the GPU build): validate physics correctness
  cheaply before paying for a GPU port, at the cost of not having
  GPU performance from day one.
- **Ray tracing + diffraction together in v1, not staged** — a bigger
  surface area to get right before anything works end-to-end, chosen
  because the combined pipeline is what makes the tool actually useful
  (a project decision, not a technical requirement).

## How to validate/reproduce

See DESIGN.md section 8 for the full list. Summary:
- `python/tests/test_diffraction.py`: FFT pipeline vs. the closed-form
  Airy pattern and Rayleigh criterion for an unobstructed circular
  aperture, then vs. known obstructed-aperture behavior.
- `python/tests/test_raytrace.py`: known singlet-lens spherical aberration
  vs. a textbook example or an equivalent `rayoptics`/`rayopt` run; a
  parabolic mirror's zero on-axis spherical aberration and its off-axis
  coma.

Tests are currently skipped stubs (`pytest.mark.skip`) pending
implementation — see the module docstrings in `python/optics/` for the
interfaces to fill in.

```sh
cd python
pip install -e ".[dev]"
pytest
```

## Open questions / next steps

- Exact Sellmeier coefficients per glass: pull from refractiveindex.info
  at implementation time (DESIGN.md section 5).
- Pupil-function sampling (pixel scale, zero-padding) needs deriving from
  the sampling theorem for each wavelength/aperture/focal-length
  combination (DESIGN.md section 5).
- Implement `surfaces.py` → `raytrace.py` → validate on the singlet lens
  before moving on to `wavefront.py`/`diffraction.py`.
- CUDA port (`cuda/`) is phase 2, not started.
