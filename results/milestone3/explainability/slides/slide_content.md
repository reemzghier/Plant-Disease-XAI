# Person C: Explainability slides (3 slides, for Canva)

Final model: class-balanced ResNet18, fingerprint 123f7e6b. Grad-CAM on layer4[-1], all 3,622 test images.
Upload the figure files from `../figs/` into Canva. Each slide has the text to paste and a short speaker note (about 40-50 seconds).

---

## Slide 1: What does the model look at?

**Title:** Grad-CAM shows the model mostly looks at the leaf and the lesions

**Figures:** `focus_per_class.png` (left), `deletion_test.png` (right).
Optional backup slide: `gradcam_correct_corn.png`, `gradcam_correct_tomato.png`, `gradcam_correct_potato.png` (one random correct image per class).

**Bullets:**
- Hottest pixel is on the leaf in 96.8% of correct predictions
- Lesion lift 1.20 (above 1 = more attention on lesions than chance); highest for tomato late blight (1.62)
- Deletion test: hiding the 20% most important pixels drops confidence from 0.99 to 0.75; hiding the 20% least important keeps it at 0.98
- Heatmaps reflect the evidence the model really uses

**Speaker note:** For each class we show one random correct image. The numbers confirm that, for most classes, the heatmap sits on the leaf and on the diseased tissue. The deletion test shows these heatmaps are faithful: removing the highlighted pixels hurts the prediction much more than removing the others.

---

## Slide 2: Main insight: a background shortcut for common rust

**Title:** Common rust is partly recognised by its black background

**Figures:** `background_test_results.png` (top), `background_test_examples.png` (bottom or as a second slide; show the first 4 rows only if space is short).

**Bullets:**
- All common rust photos have a black background; other classes are almost all grey (exception: 21 tomato late blight photos, all classified correctly)
- Common rust: Grad-CAM peaks on the leaf in only 66% of images (at least 90% for every other class)
- Replace the black background with grey: recall falls from 98.9% to 67.6% (15.1% with a tighter mask)
- Give northern leaf blight and Cercospora leaves a black background: 39.3% become "common rust"; with a light grey control, none do
- 99% accuracy hides this; field photos with natural backgrounds could fail

**Speaker note:** Accuracy looked perfect for common rust, but the explanation did not: the heat lay on the dark edges instead of the pustules. We tested it directly by swapping the background in both directions. Fix: remove or randomise the background during training.

---

## Slide 3: Where and why the model fails

**Title:** 35 errors: the model looks at the leaf but confuses similar diseases

**Figures:** `gradcam_early_blight_vs_target_spot.png` (main). All 35 errors: `gradcam_errors_1.png` to `gradcam_errors_4.png` (backup).

**Bullets:**
- 34 of 35 errors are between classes of the same crop
- Heatmaps are as leaf-focused as for correct predictions (0.69 vs 0.69 of heat on the leaf)
- Tomato early blight to target spot (10): all from photos 7681 to 7846; mostly small lesions; in at least 3, the heat for the wrong class misses the visible lesion
- Cercospora to northern leaf blight (4): heat lies on large merged streaks that look like blight lesions
- Only diseased-to-healthy error: a tomato late blight leaf with no visible lesion, predicted with 99.9% confidence

**Speaker note:** In general, the errors are not caused by the model looking away from the leaf (one septoria image is an exception). In some of them the heatmaps for the predicted and the true class cover the same area, which suggests similar symptoms. In others the true class heat is on the visible lesion, but the wrong class wins using a different part of the leaf. All ten early blight to target spot errors come from one photo series.
