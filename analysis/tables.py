"""Generate the four numerical report tables and descriptive contour responses."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from segmentation.common import ef_category

MEASURES = ["edv_ml", "esv_ml", "lvef_pct"]
PATIENT = "patient_id"
SCOPES = ["condition", "edited_views", "edited_phases"]


def split_table(patients):
    table = pd.crosstab(patients["split"], patients["ef_category"]).reindex(
        index=["train", "val", "test"], columns=["<=45", "45-55", ">=55"], fill_value=0)
    table.loc["total"] = table.sum()
    table.insert(0, "patients", table.sum(axis=1))
    table.insert(1, "image_mask_pairs", 4 * table["patients"])
    return table


def dice_table(dice):
    groups = {"All frames": dice.dice}
    for (view, phase), frame in dice.groupby(["view", "phase"], sort=True):
        groups[f"{view} {phase}"] = frame.dice
    for variable in ("ef_category", "quality"):
        for group, frame in dice.groupby(variable, sort=False):
            groups[group] = frame.dice
    return pd.DataFrame([{"group": label, "n_frames": len(values), "mean": values.mean(),
                          "sd": values.std(), "median": values.median()} for label, values in groups.items()])


def pair_metrics(reference, estimates):
    diff = estimates - reference
    return {"n": len(diff), "bias": diff.mean(), "mae": diff.abs().mean(),
            "rmse": np.sqrt((diff**2).mean()), "lower_loa": diff.mean() - 1.96 * diff.std(),
            "upper_loa": diff.mean() + 1.96 * diff.std(), "max_abs": diff.abs().max(),
            "exact_matches": int((diff == 0).sum())}


def paired_tables(measurements):
    control = measurements.loc[measurements.condition == "expert_control"]
    disk = control.loc[control.method == "camus_disk"].set_index(PATIENT).sort_index()
    area = control.loc[control.method == "area_length"].set_index(PATIENT).sort_index()
    pred = measurements.loc[measurements.condition == "unet_prediction"].set_index(PATIENT).sort_index()
    if not disk.index.equals(area.index) or not disk.index.equals(pred.index) or not disk.index.is_unique:
        raise ValueError("Each method must contain the same unique test patients")
    reference = pd.DataFrame([pair_metrics(disk.camus_label_lvef_pct, disk.lvef_pct)], index=["lvef_pct"])
    rows = []
    for comparison, other in (("segmentation", pred), ("expert_geometry", area)):
        for quantity in MEASURES:
            rows.append({"comparison": comparison, "quantity": quantity,
                         **pair_metrics(disk[quantity], other[quantity])})
    return reference, pd.DataFrame(rows)


def perturbations(measurements):
    baseline = measurements.loc[measurements.condition == "expert_control", [PATIENT, "method", *MEASURES]]
    edits = measurements.loc[~measurements.condition.isin(["expert_control", "unet_prediction"])].merge(
        baseline, on=[PATIENT, "method"], validate="many_to_one", suffixes=("", "_control"))
    signed = ["delta_" + m for m in MEASURES]
    absolute = ["abs_delta_" + m for m in MEASURES]
    for quantity, delta, magnitude in zip(MEASURES, signed, absolute):
        edits[delta] = edits[quantity] - edits[quantity + "_control"]
        edits[magnitude] = edits[delta].abs()
    scopes = edits.groupby([*SCOPES, "method"])[signed + absolute].mean().reset_index()
    return scopes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--patients", type=Path, default=Path("splits/patients.csv"))
    args = parser.parse_args()
    folder = args.results
    data = pd.read_csv(folder / "measurements.csv")
    dice = pd.read_csv(folder / "dice.csv")
    dice["ef_category"] = dice.reference_ef_pct.map(ef_category)
    key = [PATIENT, *SCOPES, "method"]
    if data.duplicated(key).any() or dice.duplicated([PATIENT, "view", "phase"]).any():
        raise ValueError("Duplicate measurement or frame")
    split_table(pd.read_csv(args.patients)).to_csv(folder / "table1_splits.csv")
    reference, comparisons = paired_tables(data)
    reference.to_csv(folder / "table2_reference.csv", index_label="quantity")
    comparisons.query("comparison == 'segmentation'").to_csv(folder / "table3_segmentation.csv", index=False)
    comparisons.query("comparison == 'expert_geometry'").to_csv(folder / "expert_geometry.csv", index=False)
    dice_table(dice).to_csv(folder / "table4_dice.csv", index=False)
    perturbations(data).to_csv(folder / "perturbation_scopes.csv", index=False)


if __name__ == "__main__":
    main()
