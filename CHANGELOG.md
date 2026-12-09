# Changelog

## 2026-12-09

- Added the original prediction archive for 100 CAMUS patients and the measurements CSV for the 50 test patients. Both files match the upstream copies byte for byte. The mask extraction command now works offline.
- Recalculated predicted and expert EDV, ESV and rounded LVEF for every test patient. All measurements and 200 frame-level Dice scores matched the CSV at its published precision. LVEF MAE was 4.46 percentage points and bias was −1.62 percentage points.

## 2026-12-08

- Added CAMUS data acquisition, the official patient split, and the final four-class U-Net. Verified the 400/50/50 split, the released artifact checksums, and checkpoint loading.
- Reproduced the publisher disk calculation, biplane area–length, and 27 contour perturbations. All 2,850 patient-level measurements matched the report worksheet for EDV, ESV, and LVEF. All 200 native-frame LV Dice values matched the original run.
- Added the four report tables and five figures. Ran the corrected R code for Figures 3–5 and verified the phase, view, subgroup, geometric comparison, and contour-sensitivity statistics against the original output.
- Credited the project group collectively and verified both model artifact downloads against their recorded SHA-256 checksums.
