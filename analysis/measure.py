"""Reproduce the held-out geometry experiment with four native masks per patient."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from geometry.area_length import area_length_volume_ml, ejection_fraction_pct
from geometry.edits import contour_xy, detect_landmarks, perturb_mask
from geometry.publisher_profiles import measure_profiles, publisher_profile
from segmentation.common import PHASES, VIEWS, image_path, read_info

KEYS = tuple(f"{view}_{phase}" for view, phase in product(VIEWS, PHASES))
EDITS = {
    "apical_cut_5mm": ("apical_truncation", 5.0),
    "basal_inward_10mm": ("basal_displacement", 10.0),
    "basal_outward_10mm": ("basal_displacement", -10.0),
}
SPLIT_SIZES = {"train": 400, "val": 50, "test": 50}


def read_cohort(splits_file, prediction_dir):
    parts = json.loads(splits_file.read_text(encoding="utf-8"))
    patients = [patient for split in SPLIT_SIZES for patient in parts[split]]
    if any(len(parts[k]) != n for k, n in SPLIT_SIZES.items()) or len(set(patients)) != 500:
        raise ValueError("Expected disjoint CAMUS patient partitions of size 400/50/50")
    expected = {(p, v, h) for p, v, h in product(parts["test"], VIEWS, PHASES)}
    with (prediction_dir / "predictions_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [(r["patient"], r["view"], r["phase"]) for r in csv.DictReader(f) if r["split"] == "test"]
    if len(rows) != len(expected) or set(rows) != expected:
        raise ValueError("Test prediction manifest must match all four frames of each official test patient")
    return sorted(parts["test"])


def load_lv(path):
    image = nib.load(path)
    values = np.asarray(image.dataobj).squeeze()
    if values.ndim != 2 or not np.isin(values, (0, 1, 2, 3)).all():
        raise ValueError(f"Expected a native CAMUS label image at {path}")
    if image.header.get_xyzt_units()[0] != "mm":
        raise ValueError(f"NIfTI spatial units must be millimetres at {path}")
    # nibabel uses (x, y). The publisher indexes (row, column) and expects row/column spacing.
    mask = (values == 1).T
    if not mask.any():
        raise ValueError(f"Empty LV mask at {path}")
    return mask, tuple(float(z) for z in image.header.get_zooms()[:2]), image.affine


def edit_landmarks(mask, spacing):
    left, right, apex, _ = detect_landmarks(contour_xy(mask, np.asarray(spacing)))
    return {"base_midpoint_xy_mm": (left + right) / 2, "apex_xy_mm": apex}


def frame_profile(mask, spacing):
    frame = {"mask": mask, "geometry": {"spacing_xy_mm": spacing}}
    profile = publisher_profile(frame)
    profile["area_mm2"] = float(mask.sum() * np.prod(spacing))
    return profile


def measure_pair(profiles, include_area_length):
    disk = measure_profiles(profiles)
    results = {"camus_disk": (disk["edv_ml"], disk["esv_ml"], disk["ef_pct"])}
    if include_area_length:
        volumes = []
        for phase in PHASES:
            two, four = (profiles[f"{view}_{phase}"] for view in VIEWS)
            volumes.append(area_length_volume_ml(two["area_mm2"], four["area_mm2"],
                                                 20 * two["step_mm"], 20 * four["step_mm"]))
        results["area_length"] = (*volumes, ejection_fraction_pct(*volumes))
    return results


def measure_patient(task):
    patient, data_root, prediction_dir = task
    expert_profiles, predicted_profiles, dice_rows = {}, {}, []
    reference = None
    for view, phase in product(VIEWS, PHASES):
        key = f"{view}_{phase}"
        gt, spacing, affine = load_lv(image_path(data_root, patient, view, phase, gt=True))
        pred, pred_spacing, pred_affine = load_lv(prediction_dir / patient / f"{patient}_{key}_pred.nii.gz")
        if (gt.shape != pred.shape or not np.allclose(spacing, pred_spacing, rtol=0, atol=1e-6)
                or not np.allclose(affine, pred_affine, rtol=0, atol=1e-4)):
            raise ValueError(f"Expert and predicted native grids differ at {patient} {key}")
        info = read_info(data_root / patient / f"Info_{view}.cfg")
        ef = float(info["EF"] if "EF" in info else info["LVef"])
        if reference is not None and reference != ef:
            raise ValueError(f"Reference EF differs between views for {patient}")
        reference = ef
        dice = 2 * np.count_nonzero(gt & pred) / (gt.sum() + pred.sum())
        dice_rows.append({"patient_id": patient, "view": view, "phase": phase,
                          "quality": info["ImageQuality"], "reference_ef_pct": ef, "dice": dice})
        expert_profiles[key] = {"expert_control": frame_profile(gt, spacing)}
        predicted_profiles[key] = frame_profile(pred, spacing)
        axis = edit_landmarks(gt, spacing)
        for edit, (family, distance) in EDITS.items():
            changed, _ = perturb_mask(gt, spacing, axis, family, distance, basal_taper_mm=30.0)
            expert_profiles[key][edit] = frame_profile(changed, spacing)

    scenarios = [("expert_control", "none", "none"), ("unet_prediction", "none", "none")]
    scenarios.extend(product(EDITS, (*VIEWS, "both"), (*PHASES, "both")))
    results = []
    for condition, views, phases in scenarios:
        if condition == "unet_prediction":
            profiles = predicted_profiles
        else:
            profiles = {}
            for view, phase in product(VIEWS, PHASES):
                key = f"{view}_{phase}"
                affected = views in (view, "both") and phases in (phase, "both")
                profiles[key] = expert_profiles[key][condition if affected else "expert_control"]
        for method, (edv, esv, ef) in measure_pair(profiles, condition != "unet_prediction").items():
            results.append({"patient_id": patient, "condition": condition, "edited_views": views,
                            "edited_phases": phases, "method": method, "edv_ml": edv, "esv_ml": esv,
                            "lvef_pct": ef, "camus_label_lvef_pct": reference})
    return results, dice_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="CAMUS database_nifti directory")
    parser.add_argument("--splits", type=Path, default=Path("splits/splits.json"))
    parser.add_argument("--predictions", type=Path, required=True, help="Extracted predictions directory")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cohort = read_cohort(args.splits, args.predictions)
    tasks = [(patient, args.data_root, args.predictions) for patient in cohort]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        values = []
        for i, result in enumerate(pool.map(measure_patient, tasks), 1):
            values.append(result)
            if i % 10 == 0:
                print(f"Processed {i}/{len(cohort)} patients", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for index, filename in enumerate(("measurements.csv", "dice.csv")):
        rows = [row for pair in values for row in pair[index]]
        pd.DataFrame(rows).to_csv(args.output / filename, index=False)


if __name__ == "__main__":
    main()
