# Lens prescriptions

Camera-lens designs used by `optics.imaging` and the desktop app (`python -m lensapp`).
Each file is one lens, in the layout lens patents use: a table of surfaces from
object to image, where some thicknesses are named variable gaps, plus a table of
those gaps at each tabulated zoom position.

## Current files: stand-in designs, not the manufacturers' prescriptions

The three lenses here were **designed in this repository** to the published
specifications of the lenses they model. The real prescriptions are not public;
the closest public data, lens-patent numerical examples, could not be retrieved
automatically. Each stand-in matches its lens's focal length range, maximum
aperture, field of view, minimum focus distance and focusing scheme. Its
aberrations are representative of a lens of that type, not of the specific
product.

| File | Models | Form | Script |
|---|---|---|---|
| `wide_9mm_f17.json` | Panasonic Leica DG Summilux 9mm f/1.7 | retrofocus prime, unit focusing to 9.5 cm | `python/scripts/design_wide9.py` |
| `zoom_12-100_f4.json` | Olympus M.Zuiko 12-100mm f/4 IS PRO | extending + - + + - + zoom, inner focus | `python/scripts/design_zoom12100.py` |
| `tele_40-150_f28.json` | Olympus M.Zuiko 40-150mm f/2.8 PRO | internal zoom (fixed length), inner focus | `python/scripts/design_tele40150.py` |

How the stand-ins are made (`python/optics/imaging/design.py`, `python/scripts/standin_common.py`):

1. **Thin-lens layout.** Group powers and gaps at each zoom position are solved
   for the EFL targets and a fixed back focus. Bundle sizes are limited too: the
   paraxial marginal ray plus the full-field chief ray must fit each group's
   diameter budget. That keeps the entrance pupil, and so the front element,
   realistic.
2. **Thick groups.** Each thin group becomes real elements (achromatized
   doublets, singlets, aspheres). Curvatures are rescaled to the group power,
   and gaps are converted from principal-plane spacing to vertex spacing.
3. **Multi-configuration optimization.** Damped least squares on real rays runs
   over all zoom positions. Fields go out to the true sensor corner, three
   wavelengths are used, and the pupil comes from an aimed-ray model. Soft
   constraints cover EFL, element thickness and edge clearance, length,
   chief-ray angle at the sensor and distortion. Field and aperture are opened
   up in stages.
4. **Clear apertures.** These are sized from real aimed rays over all zoom and
   focus states, with the `design_vignetting` pupil factors applied, so
   oblique beams are clipped the way the design intends.

Glasses are given by `nd`, `vd` and optionally `pgf` (theta_gF), the numbers
patents tabulate. They are modelled with `materials.ModelGlass`, Conrady's
dispersion formula fitted exactly to those numbers. The stand-ins use nominal
values of common glass types (lanthanum crowns, dense flints, fluor-crown ED and
so on) as design choices; these are not data about specific catalog glasses.

## Schema

```jsonc
{
  "id": "zoom_12-100_f4",            // file name without .json
  "name": "...",                      // shown in the app
  "source": {...}, "disclaimer": "...",
  "conic_convention": "k",            // "k" (sphere 0) or "K=k+1" (some patents)
  "sensor_mm": [17.3, 13.0],          // image format; the half-diagonal is the full field
  "min_focus_mm": [150, 450],         // from the sensor; one value, or one per zoom
                                      // position spread evenly in log-EFL
  "surfaces": [                       // object -> image
    {"r": 74.2, "d": 1.5, "nd": 1.84666, "vd": 23.78},     // glass after this surface
    {"r": "inf", "d": 1.0, "stop": true},                  // aperture stop
    {"r": -20.1, "d": "D3",                                // variable gap
     "asph": {"k": 0.0, "A4": 1.2e-5, "A6": -3e-8}},       // even asphere (A4..A20)
    {"sd": 9.8, ...}                                       // clear semi-diameter (optional)
  ],
  "zoom": {"efl": [12, 35, 100], "fno": [4, 4, 4],
           "gaps": {"D1": [..3 values..], ...}},           // at infinity focus
  "focus": {"group": {"D4": 1.0, "D5": -1.0}}              // focus movement per mm,
       // or {"close_distance_mm": .., "close_gaps": {...}}  // patent close-focus table
  "design_vignetting": {"0.8": 0.9, "1.0": 0.7}            // optional
}
```

Zoom gaps are interpolated with monotone cubics in log(EFL). For each state the
focus movement is solved so the paraxial image lies on the fixed sensor; this
also does the job of the focus-tracking cam between tabulated zoom positions.
Patent data in this format can replace the stand-ins without code changes.
