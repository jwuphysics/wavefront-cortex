# wavefront-cortex

JWST's optics written as a neural network. Given two defocused images of a star, it solves for
the telescope's wavefront error.

![The light path through JWST, the matching network layers, and one retrieval converging over six rounds](docs/diagram.png)

## Try it

Requires Python 3.13.

```bash
pip install git+https://github.com/jwuphysics/wavefront-cortex

wavefront-cortex fetch jw12641055001_03105_00001 jw12641055001_03104_00001
wavefront-cortex retrieve data/jw12641055001_03105_00001_nrca1_strip.fits \
                          data/jw12641055001_03104_00001_nrca1_strip.fits
```

See [docs/details.md](docs/details.md) for the Python interface, the limits of the method, and
how to reproduce the results.

Built with [camino](https://github.com/rayshrish/camino) (Ray et al. 2026) and public JWST data
from MAST.
