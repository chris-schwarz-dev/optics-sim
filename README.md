# optics-sim

A lens and telescope simulator that joins exact 3D ray tracing with Fourier-optics diffraction in one pipeline (ray trace, optical path difference, pupil function, FFT), validated by 100 tests against analytic results and an independent ray tracer.

![Traced ray layouts: an f/5 singlet showing chromatic and spherical aberration at the focus, and a folded 200 mm f/5 Newtonian telescope](assets/ray_layout.png)

## Authorship (human vs. LLM)

About 90 % of this project was done by Claude (Claude Code) and about 10 % by me. The ideas come
from my interest in astrophotography and the optics I learned at university. The goal was an intuitive feel
for the path of light through telescopes and camera lenses, and for the aberrations I ran into in
astrophotography and in university courses.

## Overview

Geometric optics tells you where rays go; wave optics tells you what the image actually looks like. This project does both from the same model. It traces real (non-paraxial) rays through spherical, conic, plane and freeform surfaces, with dispersion from Sellmeier glass data and tilted or decentered elements. It then measures the wavefront error across the exit pupil against a true reference sphere and Fourier-transforms the pupil function to get the point spread function (PSF) and modulation transfer function (MTF). Central obstructions and spider vanes enter as pupil masks.

The same pipeline is how professional lens design tools work. Here every stage is written from scratch in NumPy, and the ray tracer and FFT also run on the GPU (a CUDA kernel compiled through NVRTC, plus cuFFT).

## Results

**Diffraction through a real telescope.** A 200 mm f/5 Newtonian traced through its folded light path. On axis the parabola is perfect (0.00 waves RMS) and the image is an Airy pattern; the secondary mirror and a 4-vane spider add diffraction spikes; 0.1 degrees off axis, coma (0.27 waves RMS) smears the core.

![Newtonian PSF: clear aperture, with secondary and spider, and 0.1 degrees off-axis](assets/newtonian_psf.png)

**Aberrations.** Ray fans at three wavelengths for an f/5 singlet and an f/10 achromatic doublet, both 100 mm focal length (note the different vertical scales). For the same focal length, the doublet's F–C focal shift is at least 20 times smaller than the singlet's (checked in `test_doublet.py` at 60, 100 and 250 mm).

![Chromatic and spherical aberration ray fans, singlet vs. doublet](assets/chromatic_singlet_vs_doublet.png)

**MTF**, from the FFT of the PSF, against the closed-form diffraction limit: what a central obstruction, spherical aberration and coma cost in contrast.

![MTF curves: diffraction limit, obstruction, and aberrated systems](assets/mtf_comparison.png)

**Near-field propagation.** Angular-spectrum propagation of the field behind a circular aperture from the Fresnel regime (Fresnel number 11) to the Fraunhofer regime (0.14), and a through-focus PSF of an f/10 singlet.

![Fresnel to Fraunhofer propagation and through-focus PSF](assets/propagation_demo.png)

**Spectacle lenses.** A simplified +3.0 D / +2.0 D progressive-addition lens evaluated as worn: mean sphere and unwanted astigmatism over the wearer's gaze directions, at distance and at 40 cm.

![Progressive lens as-worn sphere and astigmatism maps](assets/progressive_lens_maps.png)

### Validation

100 tests pass, 5 skipped without optional tools (RTX 3050 Ti laptop, g++ 13.2 via MSYS2). The checks behind the numbers above include:

| Check | Agreement |
|---|---|
| Singlet and doublet ray crossings vs. the independent [`rayoptics`](https://github.com/mjhoptics/ray-optics) tracer | about 1e-6 mm, 3 wavelengths, several heights |
| Parabola off-axis coma vs. Seidel theory $3\theta/(16N^2)\,f$ | about 1% |
| Circular-aperture MTF vs. the analytic formula | within 0.02 |
| Oblique spectacle power vs. Coddington's equations | 4e-4 D at 30 degrees |
| Angular spectrum vs. Gaussian-beam width, Poisson spot, Talbot distance | exact Talbot distance; energy conserved |
| C++ and CUDA tracers vs. the NumPy tracer (double precision) | below 1e-9 mm (observed 3e-13 mm) |

The full test-by-test list is in [DESIGN.md](DESIGN.md) section 8 and in `python/tests/`.

**GPU** (`gpu_benchmark.py`, laptop RTX 3050 Ti, including host-device copies): 2M rays at 8.6 Mrays/s in double precision vs. 0.74 Mrays/s in NumPy (about 12x); a 2048² pupil FFT in 32 ms vs. 508 ms (about 16x).

## How it works

Each stage hands the next a plain data object, so the diffraction code never needs to know whether the system was a lens, a folded telescope or a spectacle lens:

```mermaid
flowchart LR
    sys["systems.py<br/>singlet, doublet, Newtonian"] -->|OpticalSystem| rt["raytrace.py<br/>trace_bundle"]
    mat["materials.py<br/>Sellmeier glass"] -->|"n(λ)"| rt
    surf["surfaces.py<br/>conic, plane, freeform"] -->|"intersect, normal"| rt
    rt -->|"hit points, OPL"| wf["wavefront.py<br/>OPD on reference sphere"]
    wf -->|"pupil OPD map"| dif["diffraction.py<br/>pupil function, FFT"]
    dif -->|PSF| mtf["MTF"]
    dif -->|"pupil field"| prop["propagation.py<br/>angular spectrum"]
    rt -->|"rays per gaze"| oph["ophthalmic.py<br/>as-worn power maps"]
    gpu["gpu.py<br/>CUDA tracer, cuFFT"] -.->|same results| rt
```

The wavefront stage measures the optical path difference (OPD) of every ray relative to the chief ray on a sphere centered on the image point, sampled in exit-pupil coordinates. That choice means fold mirrors, pupil distortion and vignetting need no special cases. The PSF is then the squared magnitude of the Fourier transform of the pupil function

$$P(x, y) = A(x, y)\, e^{\,i\, 2\pi\, W(x, y)}, \qquad \mathrm{PSF} = \left|\mathcal{F}\{P\}\right|^2, \qquad \mathrm{MTF} = \left|\mathcal{F}\{\mathrm{PSF}\}\right|,$$

where $A$ is the aperture mask (including obstructions and spider vanes) and $W$ is the OPD in waves. Diffraction is scalar (Fraunhofer via FFT, near field via the angular spectrum), which is accurate for the numerical apertures used here.

Design notes, research references, the capability matrix and the roadmap are in [DESIGN.md](DESIGN.md); the GPU port is described in [cuda/README.md](cuda/README.md).

## Quickstart

Requirements: Python 3.10 or newer. Optional: an NVIDIA GPU with CUDA 12 for the GPU tests, g++ for the C++ reference build.

```sh
cd python
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"      # Linux/macOS: .venv/bin/pip
.venv/Scripts/python -m pytest -q           # 100 tests
.venv/Scripts/python scripts/layout_demo.py # writes assets/ray_layout.png
```

Optional extras: `pip install -e ".[gpu]"` (CuPy) and `pip install -e ".[crosscheck]"` (`rayoptics`). Tests that need a missing toolchain skip cleanly.

Each figure above has a demo script in `python/scripts/`: `layout_demo.py`, `newtonian_demo.py`, `chromatic_demo.py`, `mtf_demo.py`, `propagation_demo.py`, `progressive_demo.py`, plus `psf_demo.py` and `gpu_benchmark.py`.

## Camera lens simulator

`python/lensapp` is an interactive desktop app for Micro Four Thirds camera lenses. There are sliders for zoom, focus distance and aperture. Every change re-traces the lens and updates:

- **Layout:** the cross-section with aimed ray bundles, plus first-order data (EFL, F-number and working F-number, pupils, magnification, field of view, focus travel).
- **Elements:** what every lens element does. Each element gets its shape, focal length and share of the lens's power, its glass type and why that glass is used, any aspheric surfaces, its group's role (front collector, variator, focus group…) and how far that group moves when zooming and focusing. A matrix of third-order (Seidel) contributions shows which element creates each aberration and which one cancels it.
- **Aberrations:** spot diagrams, ray fans, field curvature and astigmatism, distortion, lateral and longitudinal colour, relative illumination.
- **PSF/MTF:** polychromatic PSFs on the sensor plane, MTF against frequency and field, through-focus MTF, and an optional pixel-aperture MTF.
- **Image simulation:** a test chart or your own photo seen through the lens. The blur varies across the field, and distortion and vignetting are applied. You get a full-frame preview plus 100% crops at the centre, mid-field and corner.

Run it with `lens-simulator.bat` in the repository root, or:

```sh
cd python
.venv/Scripts/pip install -e ".[app]"      # qtpy, PyQt5, Pillow
.venv/Scripts/python -m lensapp
```

![Lens simulator, Layout tab: ray trace through the 9 mm f/1.7 stand-in design, with lens state, analysis settings and first-order data on the left](assets/lensapp_layout.png)

**The lenses are stand-ins, not the real products.** `data/lenses/` holds three lenses designed in this project to the published specifications of:

- a 9 mm f/1.7 wide-angle prime
- a 12–100 mm f/4 standard zoom
- a 40–150 mm f/2.8 telephoto zoom

Each one matches its product in focal range, F-number, rough element count and focusing scheme. The glasses are generic nd/vd types. They are not prescriptions from the manufacturers and do not reproduce the real lenses' measured performance.

The scripts in `python/scripts/design_*.py` produce them in four steps:
1. a thin-lens zoom layout;
2. conversion to thick groups;
3. a damped-least-squares optimization on real rays over all zoom and focus states;
4. sizing the clear apertures from traced rays.

A patent example prescription can replace any of them, using the same JSON schema (see [data/lenses/README.md](data/lenses/README.md)).

## Project layout

```text
python/
  optics/      surfaces, materials, ray tracer, wavefront, diffraction, propagation, ophthalmic, systems, GPU backend
  optics/imaging/  camera lenses: prescriptions with zoom/focus, paraxial solver, analyses, image simulation, lens design
  lensapp/     the interactive lens simulator (Qt + matplotlib)
  tests/       validation tests (analytic results, rayoptics cross-check, GPU vs. NumPy)
  scripts/     demos that write the figures in assets/
cuda/          optics_trace.h: one C++ source for the host reference and the CUDA kernel
data/          glass catalog (Sellmeier coefficients with sources), camera lens prescriptions
assets/        figures used in this README
DESIGN.md      research, scope, architecture, validation targets, roadmap
```

## Limitations

- Surfaces are rotationally symmetric conics, even aspheres or planes (with optional tilt and decenter), plus polynomial and gridded freeform surfaces. Aspheres and freeform surfaces are CPU only.
- Diffraction is scalar: no polarization or vectorial effects, and no coatings. Fine below a numerical aperture of about 0.7, which covers every system here.
- Obstructions are pupil masks, not traced shadows. There's no non-sequential (stray-light) tracing.
- The progressive lens is a simplified model, not an optimized commercial design, and the eye is geometric only (pupil and center of rotation, no retina or accommodation).
- The CUDA kernel runs through NVRTC; the `nvcc` build of `cuda/optics_trace.cu` exists but has not been compiled, since the development machine has no `nvcc`.
- The core PSF and MTF are monochromatic; the camera-lens layer (`optics/imaging`) sums them over wavelength.
- The camera lenses are stand-in designs (see above). Their glasses use a model dispersion fitted to nd, vd and the normal line, not catalogue data.

Next steps (DESIGN.md section 10): an optical eye model behind the spectacle lens, an optimizer for progressive designs, aspheric terms, and polychromatic PSF/MTF.

## References

- E. Hecht, *Optics* (5th ed.); M. Born and E. Wolf, *Principles of Optics*: ray optics, aberrations, scalar diffraction.
- J. W. Goodman, *Introduction to Fourier Optics*: Fourier optics, angular spectrum.
- [ray-optics](https://github.com/mjhoptics/ray-optics) by Michael Hayford: independent tracer used for cross-checks.
- Glass data: SCHOTT catalog Sellmeier coefficients via [refractiveindex.info](https://refractiveindex.info/); sources are listed per glass in `data/glass_catalog/`.

## License

MIT, see [LICENSE](LICENSE).
