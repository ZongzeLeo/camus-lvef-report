"""Biplane ellipsoid volumes in mL using areas in mm² and long axes in mm."""
import numpy as np

from . import GeometryError


def area_length_volume_ml(area_2ch_mm2, area_4ch_mm2, length_2ch_mm, length_4ch_mm):
    values = np.asarray([area_2ch_mm2, area_4ch_mm2, length_2ch_mm, length_4ch_mm], dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise GeometryError("Area-length inputs must be positive and finite")
    # Ellipsoid widths 4*A/(pi*L), with the longer observed axis as 3D length.
    # This simplifies to 8*A2*A4/(3*pi*min(L2,L4)); it is explicitly biplane.
    return float(8 / (3 * np.pi) * area_2ch_mm2 * area_4ch_mm2 / min(length_2ch_mm, length_4ch_mm) / 1000)


def ejection_fraction_pct(edv_ml, esv_ml):
    if not np.isfinite([edv_ml, esv_ml]).all() or edv_ml <= 0 or esv_ml < 0:
        raise GeometryError("Invalid EDV/ESV")
    return float(100 * (edv_ml - esv_ml) / edv_ml)  # retain negative values for explicit QC
