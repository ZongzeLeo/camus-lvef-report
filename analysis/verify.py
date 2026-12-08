"""Check the released analysis outputs against the report's cohort and precision."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def check(results):
    def read(filename):
        return pd.read_csv(results / filename)
    def near(actual, expected, precision=2):
        np.testing.assert_allclose(actual, expected, atol=0.5 * 10**-precision, rtol=0)

    split = read("table1_splits.csv").set_index("split")
    np.testing.assert_array_equal(split.loc[["train", "val", "test"], ["patients", "<=45", "45-55", ">=55"]],
                                  [[400, 199, 126, 75], [50, 27, 13, 10], [50, 23, 17, 10]])
    m = read("measurements.csv")
    keys = ["patient_id", "condition", "edited_views", "edited_phases", "method"]
    if m.duplicated(keys).any() or m.patient_id.nunique() != 50 or not m.groupby("patient_id").size().eq(57).all():
        raise ValueError("Expected 57 unique measurements in each of 50 patients")
    if not np.isfinite(m[["edv_ml", "esv_ml", "lvef_pct"]]).all().all() or (m.lvef_pct < 0).sum() != 4:
        raise ValueError("Incomplete measurements or missing signed perturbation results")

    reference = read("table2_reference.csv").iloc[0]
    np.testing.assert_equal([reference["n"], reference["exact_matches"], reference["mae"]], [50, 50, 0])
    seg = read("table3_segmentation.csv").set_index("quantity").loc[["edv_ml", "esv_ml", "lvef_pct"]]
    near(seg[["bias", "mae"]], [[-.72, 5.88], [1.02, 4.90], [-1.62, 4.46]])
    geometry = read("expert_geometry.csv").set_index("quantity")
    near(geometry.loc[["edv_ml", "esv_ml", "lvef_pct"], "bias"], [3.24, -5.26, 7.32])

    dice = read("table4_dice.csv").set_index("group")
    groups = ["All frames", "2CH ED", "2CH ES", "4CH ED", "4CH ES",
              "<=45", "45-55", ">=55", "Good", "Medium", "Poor"]
    np.testing.assert_array_equal(dice.loc[groups, "n_frames"], [200,50,50,50,50,92,68,40,94,76,30])
    near(dice.loc[groups, "mean"], [.938,.941,.920,.956,.936,.942,.935,.937,.947,.936,.916], 3)
    near(dice.loc["All frames", ["sd", "median"]].to_numpy(dtype=float), [.032, .948], 3)

    tests = read("stats_sensitivity.csv").query("scope == 'all'").set_index("condition")
    near(tests.loc[["apical_cut_5mm", "basal_inward_10mm", "basal_outward_10mm"], "mean_difference"],
         [-.77, 2.16, 3.64])
    subgroups = read("stats_subgroups.csv").set_index("factor")
    np.testing.assert_array_equal(subgroups.loc[["image quality", "reference LVEF"], "n"], [100, 50])
    near(subgroups.loc["image quality", "p_value"], .0002278, 7)
    near(subgroups.loc["reference LVEF", "p_value"], .4654, 4)
    scopes = read("perturbation_scopes.csv").query("edited_views == 'both'").set_index(
        ["condition", "method", "edited_phases"])
    near([scopes.loc[("apical_cut_5mm", "camus_disk", phase), "delta_lvef_pct"] for phase in ("ED", "ES")],
         [2.66, -3.32])
    near([scopes.loc[("basal_inward_10mm", "area_length", phase), "delta_lvef_pct"]
          for phase in ("ED", "ES", "both")], [-8.83, 9.08, 1.95])
    print("Verified 50 patients, 200 frames, 2,850 geometry estimates and the reported numerical checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    check(parser.parse_args().results)
