# Full Evaluation Report — MNIST LeNet-5 + Augmentation

**Generated automatically by `colab_lenet5_mnist_augmentation.py`**

## 1. Data
- 100 training images (10/class) saved under `img/`
- 500 augmented training images (100 × 5 augmentations)
- Test evaluation on full MNIST test set (10,000 samples)

## 2. Models
- **Before:** `model\lenet5_100_original.keras` (trained on 100 originals)
- **After:** `model\lenet5_500_augmented.keras` (trained on 500 augmented)

## 3. Overall test accuracy
| Metric | Value |
|--------|------:|
| Test accuracy (before) | 0.301600 |
| Test accuracy (after) | 0.549000 |
| Delta | +0.247400 |

## 4. Accuracy on selected 100 images (`img/`)
| Metric | Value |
|--------|------:|
| Before model | 0.280000 |
| After model | 0.610000 |

## 5. Per-digit metrics
See `per_digit_metrics.csv` (also excerpt below).

|   digit |   test_acc_before |   test_acc_after |   effectiveness_pp |   error_reduction_pct | best_augmentation   |
|--------:|------------------:|-----------------:|-------------------:|----------------------:|:--------------------|
|       0 |          0.987755 |         0.914286 |            -7.3469 |             -600      | Translation         |
|       1 |          0.880176 |         0.710132 |           -17.0044 |             -141.912  | Translation         |
|       2 |          0.734496 |         0.832364 |             9.7868 |               36.8613 | Shearing            |
|       3 |          0.033663 |         0.786139 |            75.2475 |               77.8689 | Shearing            |
|       4 |          0.204684 |         0.587576 |            38.2892 |               48.1434 | Shearing            |
|       5 |          0        |         0.132287 |            13.2287 |               13.2287 | Shearing            |
|       6 |          0        |         0.971816 |            97.1816 |               97.1816 | Shearing            |
|       7 |          0.054475 |         0.495136 |            44.0661 |               46.6049 | Shearing            |
|       8 |          0        |         0        |             0      |                0      | Rotation            |
|       9 |          0        |         0        |             0      |                0      | Rotation            |

## 6. Files in this folder
- `evaluation_metrics.json` — machine-readable summary
- `per_digit_metrics.csv`
- `confusion_matrix_test_before.csv`, `confusion_matrix_test_after.csv`
- `augmentation_impact_matrix.csv`
- `predictions_on_100_images.csv`
- `new_findings.txt`
- `figures/` — copies of all PNG plots
- `saved_models/` — copies of trained `.keras` weights

## 7. Insights (auto)
- Digit benefiting most: **6** (gain **97.18** percentage points)
- Most confused after augmentation: digit **8** (accuracy **0.0000**)
- Shape / stroke note: Digits with loops (0,6,8,9) gained more on average than line-like digits (1,7), suggesting deformations help curved topology robustness.

---

*See `new_findings.txt` for the full narrative.*
