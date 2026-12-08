"""Place controlled contour errors in the native, index-aligned image plane."""
import numpy as np
from scipy.ndimage import map_coordinates
from skimage.measure import approximate_polygon, find_contours

from . import GeometryError


def contour_xy(mask, spacing):
    contours = find_contours(mask.astype(np.uint8), 0.5, fully_connected="high")
    if len(contours) != 1:
        raise GeometryError(f"Expected one closed cavity contour; found {len(contours)}")
    contour = contours[0][:, ::-1] * spacing
    if not np.allclose(contour[0], contour[-1]):
        raise GeometryError("Open cavity contour")
    contour = contour[:-1]
    # Start simplification at the superior boundary, away from the basal chord.
    contour = np.roll(contour, -np.argmin(contour[:, 1]), axis=0)
    return np.vstack([contour, contour[0]])


def detect_landmarks(contour_xy_mm):
    """Estimate the straight basal closure and farthest contour point (apex).

    Assumes the apical end is superior and the basal closure is in the inferior
    half of the upright CAMUS view. These are mask-derived annular surrogates,
    not independently annotated anatomical landmarks.
    """
    contour = np.asarray(contour_xy_mm)
    polygon = approximate_polygon(contour, tolerance=1.0)
    low_y, high_y = contour[:, 1].min(), contour[:, 1].max()
    candidates = []
    for first, second in zip(polygon[:-1], polygon[1:]):
        left, right = (first, second) if first[0] < second[0] else (second, first)
        delta = right - left
        width = float(np.linalg.norm(delta))
        if width <= 2 * 1.0:
            continue
        angle = float(np.degrees(np.arctan2(abs(delta[1]), abs(delta[0]))))
        midpoint = (left + right) / 2
        if angle > 45.0 or midpoint[1] < low_y + 0.5 * (high_y - low_y):
            continue
        normal = np.array([-delta[1], delta[0]]) / width  # points inferiorly
        below_fraction = float(np.mean((contour - left) @ normal > 2 * 1.0))
        if below_fraction > 0.02:
            continue
        candidates.append((width, left, right, angle, below_fraction))
    if not candidates:
        raise GeometryError("No supported inferior basal chord found under the upright-view assumption")
    width, left, right, angle, below_fraction = max(candidates, key=lambda candidate: candidate[0])
    midpoint = (left + right) / 2
    apex = contour[np.argmax(np.linalg.norm(contour - midpoint, axis=1))]
    axis = apex - midpoint
    length = float(np.linalg.norm(axis))
    if length <= 0 or axis[1] >= 0 or -axis[1] / length < 0.5:
        raise GeometryError("Detected long axis is inconsistent with the upright apical-view assumption")
    return left, right, apex, {"basal_width_mm": width, "basal_angle_deg": angle,
                               "basal_support_outlier_fraction": below_fraction,
                               "basal_candidate_count": len(candidates)}


def axial_coordinates(shape, spacing_xy_mm, landmarks):
    spacing = np.asarray(spacing_xy_mm, dtype=float)
    base = np.asarray(landmarks["base_midpoint_xy_mm"], dtype=float)
    apex = np.asarray(landmarks["apex_xy_mm"], dtype=float)
    if (spacing.shape != (2,) or base.shape != (2,) or apex.shape != (2,)
            or not np.isfinite([*spacing, *base, *apex]).all() or (spacing <= 0).any()):
        raise GeometryError("Invalid perturbation coordinate system")
    length = float(np.linalg.norm(apex-base))
    if length <= 0:
        raise GeometryError("Degenerate perturbation axis")
    axis = (apex-base)/length
    yy, xx = np.indices(shape, dtype=float)
    axial = (xx*spacing[0]-base[0])*axis[0] + (yy*spacing[1]-base[1])*axis[1]
    return axial, axis, length


def perturb_mask(mask, spacing_xy_mm, landmarks, family, magnitude_mm, basal_taper_mm=30.0):
    """Return a new binary mask; positive basal displacement is toward the apex.

    Apical truncation retains z <= L-d. Basal displacement uses z'=z+d*w(z),
    w=1 below the base, linearly decreasing to zero at the taper distance.
    Its analytic inverse is sampled with nearest-neighbour interpolation.
    """
    original = np.asarray(mask)
    if original.ndim != 2 or not np.isin(original, [0, 1]).all() or original.sum() < 10:
        raise GeometryError("Perturbation requires a nonempty binary 2D mask")
    if not np.isfinite([magnitude_mm, basal_taper_mm]).all():
        raise GeometryError("Perturbation magnitudes must be finite")
    if family not in ("control", "apical_truncation", "basal_displacement"):
        raise GeometryError(f"Unknown perturbation family: {family}")
    if family == "control" and magnitude_mm != 0:
        raise GeometryError("Control displacement must be zero")
    mask = original.astype(bool)
    z, axis, length = axial_coordinates(mask.shape, spacing_xy_mm, landmarks)
    if magnitude_mm == 0:
        changed = mask.copy()
    elif family == "apical_truncation":
        if not 0 < magnitude_mm < length:
            raise GeometryError("Apical truncation must lie between zero and the long-axis length")
        changed = mask & (z <= length-magnitude_mm)
    else:
        if not 0 < abs(magnitude_mm) < basal_taper_mm < length:
            raise GeometryError("Basal deformation requires |d| < taper < long-axis length")
        d, band = magnitude_mm, basal_taper_mm
        source_z = np.where(z < d, z-d, np.where(z < band, (z-d)/(1-d/band), z))
        shift = source_z-z
        yy, xx = np.indices(mask.shape, dtype=float)
        coords = [yy+shift*axis[1]/spacing_xy_mm[1], xx+shift*axis[0]/spacing_xy_mm[0]]
        changed = map_coordinates(mask.astype(np.uint8), coords, order=0, mode="constant", cval=0,
                                  prefilter=False).astype(bool)
        # Prevent floating-point indexing from changing the undeformed region.
        changed[z >= band] = mask[z >= band]
    changed_z, original_z = z[changed], z[mask]
    audit = {
        "requested_magnitude_mm": float(magnitude_mm),
        "changed_pixels": int(np.count_nonzero(changed != mask)),
        "area_change_mm2": float((int(changed.sum())-int(mask.sum()))*np.prod(spacing_xy_mm)),
        "apical_extent_change_mm": float(changed_z.max()-original_z.max()) if changed_z.size else None,
        "basal_extent_change_mm": float(changed_z.min()-original_z.min()) if changed_z.size else None,
        "touches_border": bool(changed[[0, -1]].any() or changed[:, [0, -1]].any()),
        "empty": not bool(changed.any()),
    }
    return changed.astype(np.uint8), audit
