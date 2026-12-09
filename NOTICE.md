# Sources and attribution

The ELEC 523 project group contributed the final U-Net, preprocessing, training, inference, and frame-level segmentation evaluation. The default run directory, epoch count, and early-stopping patience match the recorded 80-epoch experiment. [Training implementation](segmentation/train.py) · [Upstream source revision](https://github.com/ZongzeLeo/523_Group_project/tree/4da750c96718d1566a81ebdea4433e7a2bfd1f2b)

The [mask archive and patient measurements](data/reference/) are unchanged copies from that training run. The CAMUS-derived data are distributed under the [CC BY-NC-SA 4.0 licence and the publisher’s research terms](geometry/vendor/LICENSE_TERMS.md). The archive contains model predictions only. Expert annotations and ultrasound images are available from the CAMUS collection cited below.

The statistical analyses and figure code come from the group’s *Statsv3_corrected.html* (1 December 2026). Figures 3–5 use the plotting blocks for Dice by phase and view, expert-mask LVEF by method, and absolute LVEF change after contour perturbation. The release reads the regenerated CSVs, uses relative paths, and fixes the jitter seed. [Report figure source](analysis/stats_figures.R)

The CAMUS images, masks, and reference ejection fractions were released by the CREATIS CAMUS investigators for noncommercial scientific research under their published terms. The original biplane notebook is distributed here with its attribution and terms. Cite S. Leclerc et al., “Deep Learning for Segmentation Using an Open Large-Scale Dataset in 2D Echocardiography,” *IEEE Transactions on Medical Imaging*, 38, 2198–2210 (2019). [CAMUS collection](https://humanheart-project.creatis.insa-lyon.fr/database/#collection/6373703d73e9f0047faa1bc8) · [Dataset terms](geometry/vendor/LICENSE_TERMS.md) · [Paper](https://doi.org/10.1109/TMI.2019.2900516)

The ELEC 523 group developed the acquisition and analysis code. The report implementation carries forward the native-grid contour edits and physical-volume calculations from the group repository. [Group analysis source](https://github.com/ZongzeLeo/523_Group_project/tree/8d9939e3e31f1165b9cf8057f507fc75348e73f7)
