# Milestone 3: Explainability (Person C)

Grad-CAM analysis of the **final model** (class-balanced ResNet18, `results/best_resnet18.pth`, SHA-256 starts with `123f7e6b`) on all 3,622 test images. The model reproduces the reported 99.03% test accuracy (35 errors) before any analysis is run.

## Contents
| Folder / file | What it is |
|---|---|
| `report/PersonC_Explainability_Report.docx` | Report section (about 1.2 pages) |
| `slides/slide_content.md` | Text and figure list for 3 slides |
| `figs/` | All figures (see below) |
| `*.csv` | All numbers behind the report (see below) |
| `scripts/` | Code that produces everything (see "How to run") |

## Figures (`figs/`)
- `gradcam_correct_tomato.png`, `_potato.png`, `_corn.png`: one random correct test image per class (original, heatmap, overlay).
- `gradcam_errors_1.png` to `_4.png`: all 35 misclassified images: heatmap for the predicted class and for the true class.
- `gradcam_early_blight_vs_target_spot.png`: the most frequent confusion next to correct images.
- `focus_per_class.png`: lesion lift and "hottest pixel on leaf" per class.
- `deletion_test.png`: faithfulness of the heatmaps.
- `background_test_examples.png`, `background_test_results.png`: common rust background test.

## Tables
- `perclass_final.csv`, `perclass_nobal.csv`: focus measurements per class (final model, and the model trained without balancing, fingerprint 14b70842).
- `errors_final.csv`: the 35 errors with confidences and photo numbers.
- `deletion_final.csv`: deletion test.
- `bgtest_final.csv` (3-pixel mask, all groups), `bgtest_corn_nodil_final.csv` (tight mask), `bgtest_corn_nobal.csv` (model without balancing), `rust_heat_before_after.csv`.
- `metrics_final.csv`, `metrics_nobal.csv`: per-image predictions and focus metrics.
- `figs_correct_examples.csv`: which random image was shown for each class.

## How to run
Needs the repository layout described in `scripts/config.py` (data in `data/`, `src/gradcam.py`, the final checkpoint at `results/best_resnet18.pth`). The no-balancing checkpoint (`adamw_lr0.0001_bs32_ep10.pth`) is only needed for the comparison. CPU is enough; total run time about 30 minutes on 2 CPU cores.
```
python scripts/step1_cams.py final results/best_resnet18.pth          # ~5 min: Grad-CAM on all test images
python scripts/step1_cams.py nobal results/checkpoints/adamw_lr0.0001_bs32_ep10.pth
python scripts/step2_tables.py            # per-class tables, error list
python scripts/step3_figs.py              # class examples, errors, focus and deletion figures
python scripts/step4_bgtest.py final results/best_resnet18.pth   # ~4 min alone: background test
python scripts/step4b_bgtest_corn.py nobal results/checkpoints/adamw_lr0.0001_bs32_ep10.pth
python scripts/step4c_nodil.py final results/best_resnet18.pth   # tight-mask check
python scripts/step5_rustfig.py           # background test figures
```
Checkpoints are not stored in Git (too large); check the fingerprint with `sha256sum results/best_resnet18.pth` before use.

## Known limitations
- Grad-CAM on layer4 has 7 x 7 resolution: it shows regions, not single spots.
- Leaf and lesion masks are colour-based and fail on a few images with saturated backgrounds.
- The background test uses automatic masks (3-pixel margin in the main result; a tighter mask gives a larger effect). Each model was trained once.
