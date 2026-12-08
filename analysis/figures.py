"""Render report Figures 1 and 2 from native masks and expert-reference measurements."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import nibabel as nib
import numpy as np
import pandas as pd

from analysis.measure import EDITS, edit_landmarks, load_lv
from geometry.edits import perturb_mask
from segmentation.common import image_path

BLUE = "#216984"
ORANGE = "#ba542b"
CONDITIONS = ("5 mm apical cut", "10 mm basal inward", "10 mm basal outward")


def save(fig, folder, filename):
    fig.savefig(folder / (filename + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def contour_example(data_root, folder):
    patient, view, phase = "patient0269", "2CH", "ES"
    mask, spacing, _ = load_lv(image_path(data_root, patient, view, phase, gt=True))
    image = np.asarray(nib.load(image_path(data_root, patient, view, phase)).dataobj).squeeze().T
    landmarks = edit_landmarks(mask, spacing)
    x, y = np.arange(mask.shape[1]) * spacing[0], np.arange(mask.shape[0]) * spacing[1]
    extent = (x[0] - spacing[0]/2, x[-1] + spacing[0]/2,
              y[-1] + spacing[1]/2, y[0] - spacing[1]/2)
    colors = ("#76e4ed", "#ffb650")
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.6))
    for ax, (family, distance), title in zip(axes, EDITS.values(), CONDITIONS):
        changed, _ = perturb_mask(mask, spacing, landmarks, family, distance, 30.0)
        center = landmarks["apex_xy_mm"] if family == "apical_truncation" else landmarks["base_midpoint_xy_mm"]
        inset = ax.inset_axes([.02, .61, .43, .37])
        for panel in (ax, inset):
            panel.imshow(image, cmap="gray", extent=extent)
            panel.contour(x, y, changed, levels=[0.5], colors=[colors[1]], linewidths=1.1)
            panel.contour(x, y, mask, levels=[0.5], colors=[colors[0]], linestyles="--", linewidths=.9)
            panel.set(xticks=[], yticks=[])
        inset.set(xlim=(center[0]-12, center[0]+12), ylim=(center[1]+11, center[1]-11))
        for spine in inset.spines.values():
            spine.set_color("white")
        ax.add_patch(Rectangle(center - [12, 11], 24, 22, fill=False, edgecolor="white", linewidth=.7))
        ax.set_title(title, fontsize=10)
    handles = [Line2D([], [], color=colors[0], linestyle="--", label="Expert contour"),
               Line2D([], [], color=colors[1], label="Edited contour")]
    legend = fig.legend(handles=handles, loc="lower center", ncol=2, facecolor="#253542", framealpha=1)
    for text in legend.get_texts():
        text.set_color("white")
    fig.subplots_adjust(left=.01, right=.99, top=.89, bottom=.17, wspace=.04)
    save(fig, folder, "fig1_contour_edits")


def reference_figure(control, folder):
    actual, measured = control.camus_label_lvef_pct, control.lvef_pct
    difference = measured - actual
    average = (measured + actual) / 2
    fig, (ax, ba) = plt.subplots(1, 2, figsize=(8.4, 3.7), layout="constrained")
    span = (min(actual.min(), measured.min()) - 3, max(actual.max(), measured.max()) + 3)
    ax.plot(span, span, "--", color="0.45", linewidth=1)
    ax.scatter(actual, measured, s=18, alpha=.65, color=BLUE)
    ax.set(xlim=span, ylim=span, xlabel="CAMUS reference LVEF (%)",
           ylabel="Expert-mask disk LVEF (%)", title="A  Agreement")
    ax.set_aspect("equal")
    for value in (difference.mean(), difference.mean() - 1.96*difference.std(),
                  difference.mean() + 1.96*difference.std()):
        ba.axhline(value, color="0.45", linestyle="--", linewidth=1)
    ba.scatter(average, difference, s=18, alpha=.65, color=BLUE)
    ba.set(xlabel="Mean of the two LVEF estimates (%)", ylabel="Disk − reference (pp)",
           title="B  Bland–Altman", ylim=(-1, 1) if difference.abs().max() == 0 else None)
    save(fig, folder, "fig2_reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    folder = args.results / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    contour_example(args.data_root, folder)
    data = pd.read_csv(args.results / "measurements.csv")
    reference_figure(data.query("condition == 'expert_control' and method == 'camus_disk'"), folder)


if __name__ == "__main__":
    main()
