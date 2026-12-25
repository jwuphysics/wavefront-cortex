# Roman Coronagraph Instrument

The subpackage `wavefront_cortex.cgi` measures the wavefront of the Roman Coronagraph Instrument
(CGI) from its phase-retrieval images. The method and results are described in a
[note](technote-cgi/main.pdf).

## Try it

```bash
wavefront-cortex fetch-cgi 0116101005001001001
wavefront-cortex retrieve-cgi data/cgi_0116101005001001001.fits
```

The first command reads only the detector rows around the star, about 80 MB. The second takes about
six minutes on one CPU core. A visit contains up to three states of the deformable mirrors. The
second command uses the one without test pokes, unless `--state` asks for another.

From Python:

```python
from wavefront_cortex import cgi

path = cgi.fetch_visit("0116101005001001001")
images = cgi.read_state(path, cgi.find_unpoked_state(path))
aperture = cgi.trace_aperture(images[0])
result = cgi.retrieve(images, cgi.CgiNetwork(aperture, images))

result.field.wavefront_nm  # wavefront error in nanometers
result.field.complex_field(aperture)  # field at the last pupil
result.chi2  # one value per lens
```

The network includes the measured aberrations of the defocus lenses. Without them, a retrieval is
twice as fast, but the wavefront below 23 cycles per pupil changes by 1.5 nm RMS:

```python
from dataclasses import replace

calibration = replace(cgi.CgiCalibration(), lens_maps=None)
network = cgi.CgiNetwork(aperture, images, calibration)
```

`cgi.find_visits("2026-10-01", "2026-12-31")` lists the visits that contain defocused images of a
star. `cgi.contrast_image` and `cgi.radial_contrast` turn a pupil field into contrast against
angular separation.

## Results

Errors of the retrieved wavefront in nanometers RMS. The random error comes from two visits half an
hour apart (Program 1161, pass 4 and Program 1111), as their difference divided by √2. The other
columns are from images simulated with JPL's diffraction model. For the last column, the aberrations
of the defocus lenses were measured from the simulated images, as in flight. The deformable mirrors
control scales up to 23 cycles per pupil.

| Scales (cycles per pupil) | Random error of one visit | Simulated, ideal lenses | Simulated, lens errors from ground tests |
|---|---|---|---|
| Below 23 | 0.31 | 0.48 | 1.6 |
| Below 60 | 1.0 | 1.3 | 2.3 |
| All | 2.8 | 3.4 | 4.3 |

Mean contrast between 3 and 9 λ/D:

| | |
|---|---|
| Speckles before the mirrors correct them | 1.5 × 10⁻⁵ |
| Speckles from the random error of one visit | 1.6 × 10⁻⁸ |
| Dark hole measured on β Carinae (Program 1118) | 3.7 × 10⁻⁸ |

In 26 held-out mirror states, the mean χ² per pixel is 1.92 for the fitted exposures and 1.83 for
exposures that were left out. If the network assumes perfect defocus lenses, these values are 2.72
and 2.23. For simulated images, the value for a new exposure is 1.16 with ideal lenses and 1.30 with
the lens errors.

The pupil images test the aberrations of the defocus lenses, which were measured without them. In
the 13 held-out states with pokes, the wavefront was retrieved from the four defocused images alone.
The pupil image that it predicts has a mean correlation of 0.74 with the observed one at 40–60 cycles
per pupil, compared with 0.65 for perfect lenses. The correlation rises in every state.

## Companion search

`search_companions.py` searches for companions of 11 UMi and β Carinae in public images from the
hybrid Lyot coronagraph (Programs 1118–1121, 2026-12-04, filter 1F). It does not use the wavefront
retrieval. No companion is detected.

![Coronagraph images of 11 UMi with simulated companions of decreasing brightness, before and after PSF subtraction](companion_limit.png)

*Images of 11 UMi, averaged over two roll angles, with north up and east to the left. All panels have
the same brightness scale. The companion is injected 0.35″ from the star, at a place where the
detection limit is typical for that separation.*

Each star was observed at two roll angles, 29–30° apart. When the telescope rolls, a companion moves
around the star but the speckles stay in place, and they are nearly the same on both stars. The other
roll and the other star are therefore subtracted from each image (angular and reference-star
differential imaging). A matched filter then combines the two rolls.

The contrast limit is the contrast at which 90% of injected companions reach a signal-to-noise ratio
of 5:

| Separation | 11 UMi | β Carinae |
|---|---|---|
| 0.15″ | 3.5 × 10⁻⁸ | 5.8 × 10⁻⁸ |
| 0.20″ | 1.3 × 10⁻⁸ | 1.9 × 10⁻⁸ |
| 0.25″ | 1.8 × 10⁻⁸ | 2.2 × 10⁻⁸ |
| 0.30″ | 1.9 × 10⁻⁸ | 2.3 × 10⁻⁸ |
| 0.35″ | 1.0 × 10⁻⁸ | 1.5 × 10⁻⁸ |
| 0.40″ | 1.4 × 10⁻⁸ | 1.5 × 10⁻⁸ |
| 0.45″ | 2.1 × 10⁻⁸ | 1.7 × 10⁻⁸ |

The highest peaks around the two stars have signal-to-noise ratios of 2.8 and 3.6. Noise alone gives
similar peaks, with medians of 3.4 and 3.9 when the rolls are combined at wrong angles.

The contrast scale depends on the brightness of the unocculted star. For β Carinae, it comes from
images in filter 1B through a neutral-density filter. For 11 UMi, it is measured relative to
β Carinae, with an uncertainty of about 8%.

These limits are specific to these observations. The mirrors had already reduced the speckles to a
contrast of 4 × 10⁻⁸, and the subtraction needs both rolls and a reference star. For other data, use
the instrument team's pipeline, [corgidrp](https://github.com/roman-corgi/corgidrp), which includes
PSF subtraction. We have not compared its limits with ours.

## Limitations

- The absolute wavefront is less certain than its changes, because an aberration that all defocus
  lenses share looks like an aberration of the telescope. In simulations, the error below 3 cycles
  per pupil is 1.1 nm, where we retrieve 3.1 nm in flight. Although the measured lens aberrations
  make the predicted images better, they hardly improve the absolute wavefront.
- χ² for new exposures is higher in flight than in simulations with realistic lens errors. We have
  not found the cause. The residuals are alike in all visits and move with the star's image, unlike
  errors of the detector or fine structure on a lens. They could still come from smooth lens errors
  that our measurement misses.
- The spacing of poked actuators is 0.2% smaller in the retrieved wavefronts than in raw pupil
  images. An error of 0.2 mm in the distance from the defocus lenses to the detector would explain
  this.
- The fits place light in the shadows of the secondary mirror and its supports. The pupil images show
  that this light is not real. It stands in for effects that the model lacks.
- Tilt is degenerate with pointing, and focus nearly so with the distance to the detector.
  `wavefront_cortex.cgi.maps.remove_pointing` removes both before maps are compared.
- The images carry little information beyond about 80 cycles per pupil, where the smoothness prior
  dominates.

## Reproduce the results

Install the package as described in [details.md](details.md), then run the scripts in `scripts/cgi`
from the top of the repository. The visits are listed beside them, in `visits.ecsv`. Scripts with
several fits accept `--workers 2` to run two at once, and the times below are for that case.

| Script | What it does |
|---|---|
| `fetch_visits.py` | Downloads the 15 visits (about 1.2 GB) |
| `measure_dark.py` | Remakes the shipped dark, which holds the fixed pattern of the detector (340 MB) |
| `measure_readout_delay.py` | Measures the delayed charge from the shadows in the pupil images |
| `scan_calibration.py` | Finds the five calibrated numbers, and tests the delayed charge (about 40 minutes) |
| `check_prescription.py` | Fits more of the optical prescription, to test it (about 20 minutes) |
| `fit_lens_maps.py` | Measures the aberrations of the defocus lenses, which come with the package (about 20 minutes) |
| `check_lens_maps.py` | Tests these maps with the pupil images of the states with pokes (about 1.5 hours) |
| `evaluate_visits.py` | Retrieves all 30 mirror states, and predicts an exposure that was left out of each (about 1.5 hours). Add `--perfect-lenses` to leave out the aberrations of the lenses |
| `compare_visits.py` | Compares visits at each spatial scale |
| `check_simulations.py` | Retrieves a known field from images made with JPL's diffraction model. Add `--lens-errors` to include the lens errors measured on the ground, and `--fit-maps` to measure and correct them |
| `compare_models.py` | Compares five versions of the model on simulations and repeated visits (about an hour) |
| `check_pupil_image.py` | Predicts the pupil image from the defocused images alone, which tests the model of the pupil lens (about 25 minutes) |
| `check_residual_origin.py` | Tests whether the residuals move with the star, the lenses, or the detector |
| `check_pokes.py` | Measures the spacing of poked actuators |
| `check_in_focus.py` | Predicts in-focus star images, which the retrieval does not use |
| `measure_contrast.py` | Measures contrast against angular separation, from the wavefront and in a dark hole |
| `search_companions.py` | Searches for companions of two stars and measures the contrast limits (about a minute, 180 MB). Add `--figure` to draw the figure above |

The note's source is in `docs/technote-cgi`. `figures/make_figures.py` and `figures/make_numbers.py`
make its figures and collect its numbers from the output of these scripts.

## Code layout

| Module | Contents |
|---|---|
| `instrument.py` | Lens shapes, distances, and filter |
| `aberration.py` | Spherical aberration of the lenses, from traced rays |
| `lens_maps.py` | Aberrations of the defocus lenses |
| `propagation.py` | Closed-form propagation weights and the pixel response |
| `readout.py` | Charge that the detector reads out late |
| `calibration.py` | Calibrated instrument terms |
| `aperture.py` | Outline of the telescope aperture, traced on the pupil image |
| `network.py` | The layers, with their linearized and adjoint forms |
| `linear.py` | The linear problem of each iteration |
| `solver.py` | Field retrieval and the calibration fit |
| `lens_fit.py` | Joint fit of the lens maps and the pupil fields of several visits |
| `archive.py` | Archive search and partial downloads |
| `data.py` | Reduction of raw frames, and reading a mirror state |
| `contrast.py` | Coronagraphic contrast from a pupil field |
| `maps.py` | Comparison of maps by spatial frequency |
| `results.py` | FITS format of a retrieved field |

## Credits

The lens shapes, distances, and measured surface maps come from JPL's public models of CGI
([Krist et al. 2023](https://doi.org/10.1117/1.JATIS.9.4.045002)). The reduction follows
[corgidrp](https://github.com/roman-corgi/corgidrp), and the filter curves are from the same
package. The data are from the commissioning of NASA's Nancy Grace Roman Space Telescope and were
obtained from the Mikulski Archive for Space Telescopes.
