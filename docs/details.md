# Details

The method and results are described in a [four-page note](technote/main.pdf).

## Results

Mean χ² per pixel for eight held-out image pairs, taken between January 2025 and September 2026.
For the masked pixels, each fit was repeated with 10% of the pixels masked. The three versions of
the network use the same regularization.

| Model | Fitted pixels | Masked pixels |
|---|---|---|
| [camino](https://github.com/rayshrish/camino), default settings | 12.3 | 25.1 |
| Network, computed optics only | 9.6 | 21.1 |
| With calibrated instrument terms | 3.8 | 8.9 |
| With calibrated pupil amplitude as well | 1.4 | 2.4 |

Simulated images with ideal noise give about 0.95, because the wavefront fit absorbs some of the
noise.

Most of the difference from camino is due to the calibration. With camino's regularization and
single wavelength, the network gives 11.3 for Program 12641 without the calibration and 2.2 with
it. Rotating camino's pupil by 0.19° lowers its χ² for the same pair from 12.6 to 9.6. The
wavefront maps from the two codes differ by 8 nm RMS.

The calibrated detector geometry agrees with the published values (SIAF PRDOPSSOC-075, aperture
`NRCA1_FP6`), which were not used in the fit:

| | Calibrated | Published |
|---|---|---|
| Rotation of rows | 0.21° | 0.23° |
| Rotation of columns | 0.14° | 0.17° |
| Pixel aspect ratio | 1.0044 | 1.0049 |

## Limitations

- The absolute accuracy has not been tested independently. Wavefront maps from observations four
  days apart agree to 3.4 nm RMS.
- Tilt is degenerate with pointing, and focus with the defocus of the lenses.
  `wavefront_cortex.nircam.maps.remove_alignment` removes both before maps are compared.
- The calibration is for detector NRCA1, which has been used for wavefront sensing since December
  2024. Earlier images were taken with NRCA3 and need their own calibration.
- The amplitude map may also absorb model errors unrelated to pupil illumination.

## Use from Python

```python
from wavefront_cortex import nircam

pair = nircam.read_pair("wlp8_cal.fits", "wlm8_cal.fits")
network = nircam.WeakLensNetwork(nircam.Calibration.nrca1())
result = nircam.retrieve(pair, network)

result.opd_nm  # wavefront error in nanometers
result.chi2  # one value per lens
```

`nircam.find_pairs("2025-01-01", "2025-12-31")` lists the pairs in the archive, and
`nircam.fetch_strip` reads only the detector rows around the star, about 6 MB of each 118 MB file.
After a mirror segment has moved, start from `nircam.find_tilted_segment`, or add `--search-tilts`
on the command line.

## Reproduce the results

```bash
git clone https://github.com/jwuphysics/wavefront-cortex
cd wavefront-cortex
pip install -e ".[dev]"
```

Then run the scripts in `scripts/nircam` from the top of the repository. The observations are
listed beside them, in `observations.ecsv`.

| Script | What it does |
|---|---|
| `fetch_observations.py` | Downloads the ten pairs (about 110 MB) |
| `fit_calibration.py` | Refits the shipped calibration |
| `evaluate_dates.py` | Makes the χ² table and tests the repeatability (about 25 minutes) |
| `compare_with_camino.py` | Fits the held-out pairs with camino (about 30 minutes). Add `--rotate-pupil 0.19` for the rotation test, or `--wavelengths 5` for the number of wavelengths in Ray et al. (2026) |
| `check_terms.py` | Tests each group of terms by itself, camino's settings, and weaker smoothing |
| `check_residual_origin.py` | Tests whether the systematic residuals come from the optics or the detector |
| `check_simulations.py` | Retrieves known wavefronts from simulated images. Add `--camino` to fit them with camino too |
| `plot_convergence.py` | Plots the image residuals and wavefront at each iteration |

## Code layout

Each instrument has its own subpackage of `wavefront_cortex`: `nircam` for JWST and `cgi` for the
Roman Coronagraph Instrument. They share only the command line, in `cli.py`. These are the modules
of `nircam`, and [cgi.md](cgi.md) lists those of `cgi`:

| Module | Contents |
|---|---|
| `instrument.py` | Constants, pupil map, and filter curve |
| `calibration.py` | Calibrated instrument terms, and their FITS format |
| `network.py` | The layers, with their linearized and adjoint forms |
| `solver.py` | Wavefront retrieval and the calibration fit |
| `starts.py` | Search for a tilted segment |
| `data.py` | Archive search, partial downloads, and reading pairs |
| `maps.py` | Comparison of wavefront maps |
| `results.py` | FITS format of a retrieved wavefront |

The note's source is in `docs/technote`. Its figures come from `figures/loop.tex` and
`figures/make_figures.py`.

Run the tests with `pytest`, or `pytest -m "not slow"` for the quick ones. The tests of each
instrument are in `tests/nircam` and `tests/cgi`.

## Credits

The pupil map, filter curve, and image cutouts come from camino, described in
[Ray et al. (2026)](https://doi.org/10.1017/pasa.2026.10281). The images are from the NASA/ESA/CSA
James Webb Space Telescope and were obtained from the Mikulski Archive for Space Telescopes.
