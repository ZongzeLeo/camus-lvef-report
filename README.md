# Automated Left Ventricular Ejection Fraction Measurement Using Deep Learning and Geometric Modelling

Code accompanying the ELEC 523 report. The study used the official CAMUS split of 400 training, 50 validation, and 50 test patients. Each test patient contributed two apical views at end-diastole and end-systole. A four-class U-Net supplied the predicted contours. All volume measurements used label 1, the LV cavity.

## Prediction masks and patient measurements

- [U-Net prediction masks (tar.gz)](data/reference/unet_e80_masks.tar.gz) cover 50 validation and 50 test patients. Each of the 400 frames has a raw mask and a post-processed mask. Use `*_pred.nii.gz` for measurement. The included `predictions_manifest.csv` identifies each frame, split and pixel spacing.
- The [patient measurements CSV](data/reference/per_case_results_with_volumes.csv) contains one row per test patient, with image quality by view, Dice by frame, and predicted and expert EDV, ESV and LVEF. The mean absolute difference between `pred_publisher_ef_rounded_pct` and `ref_ef_pct` is 4.46 percentage points across the 50 patients.

`python -m data.fetch_run` verifies and extracts the included archive into `runs/unet_e80/predictions/` without network access. The [CAMUS terms and citation](NOTICE.md) apply to these data.

## Reproduce the report

Use Python 3.12 and R 4.5 with dplyr, tidyr, and ggplot2. Run the commands from the repository root. The download retrieves the annotated CAMUS frames, expert masks, patient partitions, and metadata under the publisher’s research terms. [CAMUS data and terms](https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8)

```sh
python -m pip install -r requirements.txt
Rscript -e "install.packages(c('dplyr', 'tidyr', 'ggplot2'), repos='https://cloud.r-project.org')"
python -m data.download_camus --output data/raw
python segmentation/make_splits.py --data-root data/raw/database_nifti --official-split-dir data/raw/database_split
python -m data.fetch_run
python -m analysis.measure --data-root data/raw/database_nifti --predictions runs/unet_e80/predictions --workers 4
python -m analysis.tables
python -m analysis.figures --data-root data/raw/database_nifti
Rscript analysis/stats_figures.R
python -m analysis.verify
```

The measurement script reads the archived, post-processed native-grid predictions and writes one row per patient, method, and condition to `results/measurements.csv`. Statistical tables and figures are generated in `results/`. Only the archived test predictions enter the report comparisons.

| Report item | Implementation | Verified result |
|---|---|---|
| Table 1 and Appendix Table 4, cohort and segmentation | [Patient split](segmentation/make_splits.py) · [Native-frame Dice](analysis/measure.py) | 200 test frames. Mean LV Dice 0.938, SD 0.032 |
| Fig. 2 and Table 2, expert-mask validation | [Publisher notebook](geometry/vendor/script_camus_ef.ipynb) · [Disk profiles](geometry/publisher_profiles.py) | 50/50 rounded CAMUS LVEF labels reproduced. MAE 0.00 percentage points (pp) |
| Fig. 3 and Table 3, segmentation error | [Final U-Net](segmentation/unet.py) · [Paired tests and statistical figures](analysis/stats_figures.R) | Predicted minus expert LVEF bias −1.62 pp, MAE 4.46 pp |
| Fig. 4, expert-mask geometric comparison | [Biplane area–length](geometry/area_length.py) | Area–length minus CAMUS disk LVEF averaged +7.32 pp across 50 patients |
| Figs. 1 and 5, error injection | [Edit placement and contours](analysis/figures.py) · [LVEF sensitivity plot](analysis/stats_figures.R) | 27 edits per patient. The area–length minus disk difference in mean absolute LVEF change was −0.77 pp for apical truncation, +2.16 pp for inward basal displacement, and +3.64 pp for outward displacement |

The CAMUS disk routine uses the longest of the four axes to set a common disk height, rounds EDV and ESV to mL, then rounds LVEF to a whole percent. Area–length uses native cavity areas and the remeasured publisher axes, with phase volume $8 A_{2} A_{4}/(3\pi\min(L_{2},L_{4}))$ in mm³. The 5 mm apical cut and ±10 mm basal shifts use the original expert contour to place each edit. Basal displacement tapers to zero over 30 mm. Each method is compared with its own unmodified estimate for the same patient. The four negative area–length LVEF values induced by single-phase edits are retained.

The corrected R analysis generates Figures 3–5. Phase and view comparisons use patient-paired Wilcoxon signed-rank tests. The image-quality comparison uses Kruskal–Wallis on 100 patient-view means (*p* = 0.0002278). The LVEF-category comparison uses Kruskal–Wallis on 50 patient means (*p* = 0.4654). [Figure and statistics code](analysis/stats_figures.R)

## Run the final U-Net

The selected checkpoint came from epoch 59 of the 80-epoch training run (validation LV Dice 0.9429). To rerun native-grid inference, install PyTorch and fetch the published checkpoint. [Checkpoint download and mask extraction](data/fetch_run.py)

```sh
python -m pip install -r requirements-training.txt
python -m data.fetch_run --checkpoint
python segmentation/predict.py --data-root data/raw/database_nifti --checkpoint runs/unet_e80/best.pt --out-dir runs/reinference/predictions --split test
```

To train from initialization, run `python segmentation/train.py --data-root data/raw/database_nifti --out-dir runs/retrained --epochs 80 --patience 80` after preparing the split. The checkpoint was verified on CPU across all 200 test frames. CPU inference differed from the archived GPU predictions at 182 LV pixel labels in total. The archived predictions reproduce all reported Dice and geometry measurements. Source credits and the publisher’s citation are in [NOTICE](NOTICE.md).
