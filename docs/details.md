# Details

## Results

Mean χ² per pixel, averaged over both images. All three networks use the same smoothing, and
the fitted values were held fixed.

| Network | Eight dates not used in the fit |
|---|---|
| Computed optics only | 9.6 |
| Plus detector rotation, pixel shape, blur, and lens terms | 3.8 |
| Plus the mirror amplitude map | 1.4 |

The dates run from January 2025 to September 2026. On simulated images with pure noise, χ²
settles near 0.9 because the wavefront map absorbs some of the noise.

On the December 17, 2025 pair, [camino](https://github.com/rayshrish/camino)'s default pixel
fit gives 13.5 (WLP8) and 13.0 (WLM8). This network gives 1.2 for both, but that is the pair its
calibration was fitted to, so the eight dates above are the fairer guide. Rotating camino's
pupil map by the angle found here brings camino down to 10.2 and 9.7.

The fitted detector geometry agrees with the instrument's published values (SIAF
PRDOPSSOC-075, aperture `NRCA1_FP6`), which the fit did not use:

| | Fitted | Published |
|---|---|---|
| Tilt of pixel rows | 0.21° | 0.23° |
| Tilt of pixel columns | 0.14° | 0.17° |
| Pixel height / width | 1.0044 | 1.0049 |

## Limits

- Although maps from two observations four days apart agree to 3.4 nm RMS, no independent
  measurement tests their absolute accuracy.
- A pair cannot separate tilt from pointing, or focus from an error in the lenses' defocus.
  `wavefront_cortex.maps.remove_alignment` subtracts those terms before maps are compared.
- The shipped calibration is for detector NRCA1, which has been used for wavefront sensing
  since December 2024. Earlier pairs were taken on NRCA3 and need their own calibration.
- The amplitude map may include fixed errors other than uneven illumination. It improves the
  fit on dates it has not seen, but that does not show what causes the pattern.

## Use from Python

```python
from wavefront_cortex import Calibration, WeakLensNetwork, read_pair, retrieve

pair = read_pair("wlp8_cal.fits", "wlm8_cal.fits")
network = WeakLensNetwork(Calibration.nrca1())
result = retrieve(pair, network)

result.opd_nm  # wavefront error in nanometers
result.chi2  # one value per lens
```

`find_pairs("2025-01-01", "2025-12-31")` lists the pairs in the archive, and `fetch_strip`
reads only the detector rows around the star, about 6 MB of each 118 MB file. After a mirror
segment has moved, start from `find_tilted_segment`, or add `--search-tilts` on the command
line.

## Reproduce the results

```bash
git clone https://github.com/jwuphysics/wavefront-cortex
cd wavefront-cortex
pip install -e ".[dev]"
```

Then run these from the top of the repository. The observations are listed in
`scripts/observations.ecsv`.

| Script | What it does |
|---|---|
| `fetch_observations.py` | Downloads the ten pairs (about 110 MB) |
| `fit_calibration.py` | Refits the shipped calibration |
| `evaluate_dates.py` | Makes the χ² table and the repeatability test (about 10 minutes on two cores) |
| `plot_convergence.py` | Plots the residual and wavefront after each round |
| `compare_with_camino.py` | Fits the same pair with camino. Add `--rotate-pupil 0.19` for the rotation test |

## Code layout

| Module | Contents |
|---|---|
| `instrument.py` | Constants, pupil map, and filter curve |
| `calibration.py` | The terms fitted once, and their FITS format |
| `network.py` | The layers, with their linearized and adjoint forms |
| `solver.py` | Wavefront retrieval and the calibration fit |
| `starts.py` | Search for a tilted segment |
| `data.py` | Archive search, partial downloads, and reading pairs |
| `maps.py` | Comparison of wavefront maps |

Run the tests with `pytest`, or `pytest -m "not slow"` for the quick ones.

## Credits

The pupil map, filter curve, and image cutouts come from camino, described in
[Ray et al. (2026)](https://doi.org/10.1017/pasa.2026.10281). The images are from the NASA/ESA/CSA
James Webb Space Telescope and were obtained from the Mikulski Archive for Space Telescopes.
