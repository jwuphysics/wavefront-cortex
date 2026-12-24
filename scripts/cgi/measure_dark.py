"""Measure the fixed pattern of the detector, and save it with the package."""

import numpy as np
from astropy.io import fits

from wavefront_cortex.cgi.data import DARK_AREA, DARK_PATH, average_darks


def main() -> None:
    """Average 200 dark frames and store them as whole electrons."""
    dark = np.round(average_darks()).astype(np.int16)
    hdu = fits.CompImageHDU(dark, compression_type="RICE_1")
    hdu.header["BUNIT"] = "electron"
    hdu.header["ROW0"], hdu.header["COLUMN0"] = (area.start for area in DARK_AREA)
    hdu.header["VISITID"] = ("0110001002002001001", "Source of the dark frames")
    hdu.writeto(DARK_PATH, overwrite=True)
    print(f"saved {DARK_PATH}: standard deviation {dark.std():.0f} electrons")


if __name__ == "__main__":
    main()
