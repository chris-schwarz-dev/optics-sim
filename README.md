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

All 12 tests pass (see DESIGN.md section 7a for what was actually found
and adjusted during implementation, including a real mirror-sign bug the
exact ray tracer caught):

```sh
cd python
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v
```

- `test_materials.py`: N-BK7's Sellmeier formula reproduces its published
  nd, and shows normal dispersion (blue index > red index).
- `test_raytrace.py`: a well-defined paraxial focus emerges from the
  exact tracer with no paraxial approximation built in; the singlet's
  marginal ray focuses shorter than its paraxial ray (undercorrected
  spherical aberration) and blue focuses shorter than red (chromatic
  aberration); a parabolic mirror shows exactly zero on-axis spherical
  aberration and growing off-axis coma/astigmatism blur.
- `test_diffraction.py`: the FFT pipeline matches the closed-form Airy
  pattern and Rayleigh criterion for an unobstructed aperture, and a
  central obstruction measurably increases energy in the diffraction
  rings, vs. the unobstructed case.
- `test_wavefront.py`: the ray-trace → OPD bridge is zero near-axis and
  grows monotonically with aperture height, consistent with the
  spherical aberration direction confirmed directly in test_raytrace.py.

Demo scripts (`python/scripts/`, write PNGs to `assets/`) show this
end-to-end, not just via test assertions: `spot_diagram.py` (the classic
spherical-aberration S-curve), `psf_demo.py` (diffraction-limited Airy
pattern vs. the singlet's real, visibly-broadened aberrated PSF), and
`newtonian_demo.py` (the obstruction + 4-vane spider's diffraction spikes
and ring-brightening).

## Open questions / next steps

- `achromatic_doublet` is still unimplemented — needs a second (flint)
  glass's verified Sellmeier coefficients in `data/glass_catalog/`.
- `wavefront.py`'s OPD uses a flat reference plane, not a true reference
  sphere — fine for the slow (f/5), on-axis cases validated here; revisit
  before trusting it quantitatively for fast or off-axis systems.
- Off-axis (2D, non-rotationally-symmetric) OPD maps — needed for a real
  coma/astigmatism-aware PSF — aren't implemented; only the on-axis
  radially-symmetric case is.
- A physically-folded Newtonian secondary needs tilt/decenter support in
  `surfaces.py`, which v1 doesn't have (DESIGN.md section 7a / `systems.py`).
- CUDA port (`cuda/`) is phase 2, not started.
