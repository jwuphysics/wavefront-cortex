# wavefront-cortex

Phase retrieval for JWST/NIRCam and the Roman Coronagraph Instrument, with the optics written as a
neural network. Given defocused images of a star, it retrieves the telescope's wavefront error.

![Light path through JWST, the corresponding network layers, and the convergence of one retrieval](docs/diagram.png)

## Try it

Requires Python 3.13.

```bash
pip install git+https://github.com/jwuphysics/wavefront-cortex

wavefront-cortex fetch jw12641055001_03105_00001 jw12641055001_03104_00001
wavefront-cortex retrieve data/jw12641055001_03105_00001_nrca1_strip.fits \
                          data/jw12641055001_03104_00001_nrca1_strip.fits
```

The method and results are described in a [four-page note](docs/technote/main.pdf). See
[docs/details.md](docs/details.md) for the Python interface and the scripts that reproduce the
results.

For the Roman Coronagraph Instrument:

```bash
wavefront-cortex fetch-cgi 0116101005001001001
wavefront-cortex retrieve-cgi data/cgi_0116101005001001001.fits
```

These results have their own [note](docs/technote-cgi/main.pdf) and
[details page](docs/cgi.md).

## Companions at a contrast of 10⁻⁸

![Coronagraph images of 11 UMi with simulated companions of decreasing brightness, before and after PSF subtraction](docs/companion_limit.png)

In December 2026, the Roman Coronagraph Instrument observed the star 11 UMi at two roll angles. Each
column shows the same data with a fainter companion injected 0.35″ from the star. In the raw images,
speckles hide all but the brightest. After PSF subtraction, companions can be detected down to a
contrast of 10⁻⁸.

This limit applies to these observations. The [companion search](docs/cgi.md#companion-search)
explains the method and lists the limits at other separations.

Built with [camino](https://github.com/rayshrish/camino) (Ray et al. 2026) and public JWST and
Roman data from MAST.
