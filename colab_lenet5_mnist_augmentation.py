"""
CSAL4333 Assignment 2 - LeCun-style Label-Preserving Augmentation on MNIST
Google Colab ready script.

Outputs generated (PNG):
- all_augmentations_comparison.png
- confusion_matrix_before.png
- confusion_matrix_after.png
- per_digit_accuracy.png
- augmentation_effectiveness.png
- misclassification_network.png
- confidence_distribution.png
- augmentation_impact_matrix.png
- error_reduction.png

Additional outputs:
- comparison_table_1_rotation.png ... comparison_table_5_elastic.png
- new_findings.txt
"""

import glob
import json
import os
import shutil
import random
import subprocess
import sys
from typing import Dict, List, Tuple

import numpy as np


def ensure_package(pkg: str) -> None:
    try:
        __import__(pkg)
    except Exception:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


# Colab-friendly dependency setup
for p in ["tensorflow", "matplotlib", "scipy", "seaborn", "pandas", "networkx", "scikit-learn"]:
    ensure_package(p)

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import seaborn as sns
import tensorflow as tf
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates, rotate, shift, zoom
from sklearn.metrics import confusion_matrix


SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

OUTPUT_DIR = "mnist_lenet5_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 100 MNIST samples saved here; training + predictions use this folder as source of truth
IMG_DIR = "img"
os.makedirs(IMG_DIR, exist_ok=True)

MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

# LeCun-style conservative distortion preset
ROT_RANGE = (-12, 12)         # small rotation
SHIFT_RANGE = (-3, 3)         # few-pixel translation
SCALE_RANGE = (0.8, 1.2)      # assignment-required global scaling
SHEAR_RANGE = (-0.15, 0.15)   # small slant
SQUEEZE_RANGE = (0.9, 1.1)    # anisotropic squeeze/stretch
ELASTIC_ALPHA = 15
ELASTIC_SIGMA = 3


# -----------------------------
# 1) Load MNIST and choose 100 images (10 per digit)
# -----------------------------
(x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

selected_images = []
selected_labels = []
for d in range(10):
    idx = np.where(y_train_full == d)[0][:10]  # 10 per digit
    selected_images.append(x_train_full[idx])
    selected_labels.append(y_train_full[idx])

x_train_100 = np.concatenate(selected_images, axis=0).astype(np.float32)
y_train_100 = np.concatenate(selected_labels, axis=0).astype(np.int64)


def save_100_images_to_folder(images: np.ndarray, labels: np.ndarray, folder: str) -> None:
    """Save 100 grayscale PNGs: {idx:03d}_label_{y}.png"""
    for i in range(len(images)):
        fname = f"{i:03d}_label_{int(labels[i])}.png"
        path = os.path.join(folder, fname)
        arr = np.clip(images[i], 0, 255).astype(np.uint8)
        # (28,28) -> (28,28,1) for Keras save
        tf.keras.utils.save_img(path, arr[..., np.newaxis], data_format="channels_last")


def load_100_images_from_folder(folder: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load images and labels from img/*.png (sorted by index)."""
    paths = sorted(glob.glob(os.path.join(folder, "*.png")))
    if len(paths) != 100:
        raise RuntimeError(f"Expected 100 PNG files in {folder}, found {len(paths)}")
    xs = []
    ys = []
    for p in paths:
        img = tf.keras.utils.load_img(p, color_mode="grayscale", target_size=(28, 28))
        x = tf.keras.utils.img_to_array(img).squeeze(-1).astype(np.float32)
        base = os.path.basename(p)
        # format: 000_label_7.png
        part = base.split("_label_")[1].replace(".png", "")
        ys.append(int(part))
        xs.append(x)
    return np.array(xs), np.array(ys, dtype=np.int64)


# Persist dataset slice to disk, then reload so all training/prediction uses these files
save_100_images_to_folder(x_train_100, y_train_100, IMG_DIR)
x_train_100, y_train_100 = load_100_images_from_folder(IMG_DIR)
manifest = pd.DataFrame(
    {
        "index": np.arange(100),
        "filename": [f"{i:03d}_label_{int(y_train_100[i])}.png" for i in range(100)],
        "true_label": y_train_100,
    }
)
manifest.to_csv(os.path.join(IMG_DIR, "manifest.csv"), index=False)


# -----------------------------
# 2) Augmentation functions (exactly 5)
# -----------------------------
def clip_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


def center_crop_or_pad(img: np.ndarray, target_h: int = 28, target_w: int = 28) -> np.ndarray:
    h, w = img.shape
    # crop if too large
    if h > target_h:
        top = (h - target_h) // 2
        img = img[top : top + target_h, :]
    if w > target_w:
        left = (w - target_w) // 2
        img = img[:, left : left + target_w]
    # pad if too small
    h, w = img.shape
    if h < target_h or w < target_w:
        pad_h = target_h - h
        pad_w = target_w - w
        img = np.pad(
            img,
            ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
            mode="constant",
            constant_values=0,
        )
    return img


def aug_rotation(img: np.ndarray) -> Tuple[np.ndarray, str]:
    ang = random.uniform(*ROT_RANGE)
    out = rotate(img, ang, reshape=False, order=1, mode="constant", cval=0)
    return clip_u8(out), f"Rotation angle={ang:.1f} deg (small rotation)"


def aug_translation(img: np.ndarray) -> Tuple[np.ndarray, str]:
    dx = random.randint(*SHIFT_RANGE)
    dy = random.randint(*SHIFT_RANGE)
    out = shift(img, shift=(dy, dx), order=1, mode="constant", cval=0)
    return clip_u8(out), f"Translation dx={dx}, dy={dy} px (few-pixel shift)"


def aug_scaling(img: np.ndarray) -> Tuple[np.ndarray, str]:
    # Include both global scale and slight anisotropic squeezing (paper-style affine distortion)
    g = random.uniform(*SCALE_RANGE)
    sx = g * random.uniform(*SQUEEZE_RANGE)
    sy = g * random.uniform(*SQUEEZE_RANGE)
    z = zoom(img, (sy, sx), order=1, mode="constant", cval=0)
    out = center_crop_or_pad(z, 28, 28)
    return clip_u8(out), f"Scale={g:.2f}x with squeeze sx={sx:.2f}, sy={sy:.2f}"


def aug_shearing(img: np.ndarray) -> Tuple[np.ndarray, str]:
    k = random.uniform(*SHEAR_RANGE)
    h, w = img.shape
    matrix = np.array([[1.0, 0.0], [k, 1.0]], dtype=np.float32)
    center = np.array([h / 2.0, w / 2.0], dtype=np.float32)
    offset = center - matrix @ center
    out = affine_transform(img, matrix=matrix, offset=offset, order=1, mode="constant", cval=0)
    return clip_u8(out), f"Horizontal shear k={k:.2f} (small slant)"


def aug_elastic(img: np.ndarray) -> Tuple[np.ndarray, str]:
    alpha = ELASTIC_ALPHA
    sigma = ELASTIC_SIGMA
    h, w = img.shape
    dx = (np.random.rand(h, w) * 2 - 1)
    dy = (np.random.rand(h, w) * 2 - 1)
    dx = gaussian_filter(dx, sigma=sigma, mode="constant", cval=0) * alpha
    dy = gaussian_filter(dy, sigma=sigma, mode="constant", cval=0) * alpha
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    indices = np.reshape(yy + dy, (-1, 1)), np.reshape(xx + dx, (-1, 1))
    out = map_coordinates(img, indices, order=1, mode="constant", cval=0).reshape(h, w)
    return clip_u8(out), "Elastic distortion alpha=15, sigma=3 (LeCun Figure 7 style)"


augmentations: List[Tuple[str, callable]] = [
    ("Rotation", aug_rotation),
    ("Translation", aug_translation),
    ("Scaling", aug_scaling),
    ("Shearing", aug_shearing),
    ("Elastic Distortion", aug_elastic),
]


def diff_metrics(orig: np.ndarray, aug: np.ndarray, threshold: float = 25.0):
    """How much pixel-level change: % pixels above threshold, mean abs diff (MAD)."""
    diff = np.abs(aug.astype(np.float32) - orig.astype(np.float32))
    mask = diff > threshold
    return float(mask.mean() * 100.0), float(diff.mean()), mask


# -----------------------------
# 3) Build augmented training set (500 images = 100 x 5)
# -----------------------------
x_train_500 = []
y_train_500 = []
aug_descriptions = {name: [] for name, _ in augmentations}

for img, label in zip(x_train_100, y_train_100):
    for aug_name, aug_fn in augmentations:
        out, desc = aug_fn(img)
        x_train_500.append(out)
        y_train_500.append(label)
        aug_descriptions[aug_name].append(desc)

x_train_500 = np.array(x_train_500, dtype=np.float32)
y_train_500 = np.array(y_train_500, dtype=np.int64)


# -----------------------------
# 4) Visual comparison figures
# -----------------------------
# all_augmentations_comparison.png (rows=5 aug, cols=10 digits)
rep_by_digit = {}
for d in range(10):
    rep_by_digit[d] = x_train_100[np.where(y_train_100 == d)[0][0]]

fig, axes = plt.subplots(5, 10, figsize=(22, 12))
for r, (aug_name, aug_fn) in enumerate(augmentations):
    for c in range(10):
        orig = rep_by_digit[c]
        aug_img, desc = aug_fn(orig)
        pct, mad, _ = diff_metrics(orig, aug_img)
        axes[r, c].imshow(aug_img, cmap="gray", vmin=0, vmax=255)
        axes[r, c].axis("off")
        short = desc if len(desc) <= 48 else desc[:45] + "..."
        axes[r, c].set_title(
            f"D{c} | {aug_name}\n{short}\nΔ {pct:.1f}% px  MAD {mad:.1f}",
            fontsize=5.5,
        )
        if c == 0:
            axes[r, c].set_ylabel(aug_name, fontsize=10)
plt.suptitle(
    "MNIST augmentations — each panel: operation + random params + "
    "Δ% = % of pixels changed (>25 gray levels), MAD = mean |Δintensity|",
    fontsize=11,
    fontweight="bold",
)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(OUTPUT_DIR, "all_augmentations_comparison.png"), dpi=170, bbox_inches="tight")
plt.close()


# 5 comparison tables (one per augmentation) with original + augmented + label status
sample_digits = [1, 2, 4, 5, 8, 9]
for i, (aug_name, aug_fn) in enumerate(augmentations, start=1):
    fig, ax = plt.subplots(2, len(sample_digits), figsize=(20, 7))
    fig.suptitle(
        f"Table {i}: {aug_name} | Δ% = pixel change rate, MAD = mean abs intensity diff | Label preserved",
        fontsize=12,
        fontweight="bold",
    )
    for c, d in enumerate(sample_digits):
        orig = rep_by_digit[d]
        aug, desc = aug_fn(orig)
        pct, mad, mask = diff_metrics(orig, aug)
        ax[0, c].imshow(orig, cmap="gray", vmin=0, vmax=255)
        ax[0, c].set_title(f"Before digit {d}\n(original, no aug)", fontsize=8)
        ax[0, c].axis("off")

        ax[1, c].imshow(aug, cmap="gray", vmin=0, vmax=255)
        if np.any(mask):
            ax[1, c].contour(mask.astype(np.uint8), levels=[0.5], colors="red", linewidths=0.55)
        short = desc if len(desc) <= 52 else desc[:49] + "..."
        ax[1, c].set_title(
            f"After: {aug_name}\n{short}\nΔ {pct:.1f}%  MAD {mad:.1f}  label OK",
            fontsize=7,
        )
        ax[1, c].axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    file_stub = aug_name.lower().replace(" ", "_")
    save_name = f"comparison_table_{i}_{file_stub}.png"
    plt.savefig(os.path.join(OUTPUT_DIR, save_name), dpi=170, bbox_inches="tight")
    plt.close()


# -----------------------------
# 5) LeNet-5 model
# -----------------------------
def build_lenet5():
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(6, kernel_size=5, activation="tanh", padding="valid"),
            tf.keras.layers.AveragePooling2D(pool_size=2),
            tf.keras.layers.Conv2D(16, kernel_size=5, activation="tanh", padding="valid"),
            tf.keras.layers.AveragePooling2D(pool_size=2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(120, activation="tanh"),
            tf.keras.layers.Dense(84, activation="tanh"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def prep_x(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32) / 255.0)[..., np.newaxis]


X100 = prep_x(x_train_100)
Y100 = y_train_100
X500 = prep_x(x_train_500)
Y500 = y_train_500
Xtest = prep_x(x_test)
Ytest = y_test

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)
]

# Train on original 100
model_before = build_lenet5()
hist_before = model_before.fit(
    X100, Y100, epochs=25, batch_size=16, validation_split=0.2, verbose=0, callbacks=callbacks
)

# Train on augmented 500
model_after = build_lenet5()
hist_after = model_after.fit(
    X500, Y500, epochs=25, batch_size=32, validation_split=0.2, verbose=0, callbacks=callbacks
)

# Save trained models for reuse / submission
path_before = os.path.join(MODEL_DIR, "lenet5_100_original.keras")
path_after = os.path.join(MODEL_DIR, "lenet5_500_augmented.keras")
model_before.save(path_before)
model_after.save(path_after)
with open(os.path.join(MODEL_DIR, "README.txt"), "w", encoding="utf-8") as f:
    f.write(
        "Saved Keras models:\n"
        f"  - {path_before}  (trained on 100 images from img/)\n"
        f"  - {path_after}   (trained on 500 augmented images)\n"
        "\nLoad example:\n"
        "  import tensorflow as tf\n"
        f"  m = tf.keras.models.load_model(r'{path_before}')\n"
    )
print(f"Saved models:\n  {path_before}\n  {path_after}")


# -----------------------------
# 6) Predictions and metrics
# -----------------------------
proba_before = model_before.predict(Xtest, verbose=0)
proba_after = model_after.predict(Xtest, verbose=0)
y_pred_before = np.argmax(proba_before, axis=1)
y_pred_after = np.argmax(proba_after, axis=1)
conf_before = np.max(proba_before, axis=1)
conf_after = np.max(proba_after, axis=1)

cm_before = confusion_matrix(Ytest, y_pred_before, labels=np.arange(10))
cm_after = confusion_matrix(Ytest, y_pred_after, labels=np.arange(10))

per_digit_acc_before = cm_before.diagonal() / cm_before.sum(axis=1)
per_digit_acc_after = cm_after.diagonal() / cm_after.sum(axis=1)
effectiveness_score = (per_digit_acc_after - per_digit_acc_before) * 100.0
error_before = 1.0 - per_digit_acc_before
error_after = 1.0 - per_digit_acc_after
error_reduction_pct = (error_before - error_after) / np.maximum(error_before, 1e-8) * 100.0

# Predictions on the 100 images loaded from img/ (same tensors as training)
proba_100_before = model_before.predict(X100, verbose=0)
proba_100_after = model_after.predict(X100, verbose=0)
y100_pred_before = np.argmax(proba_100_before, axis=1)
y100_pred_after = np.argmax(proba_100_after, axis=1)
conf100_before = np.max(proba_100_before, axis=1)
conf100_after = np.max(proba_100_after, axis=1)

pred_df = pd.DataFrame(
    {
        "index": np.arange(len(Y100)),
        "true_label": Y100,
        "pred_before": y100_pred_before,
        "conf_before": np.round(conf100_before, 4),
        "correct_before": y100_pred_before == Y100,
        "pred_after": y100_pred_after,
        "conf_after": np.round(conf100_after, 4),
        "correct_after": y100_pred_after == Y100,
    }
)
pred_df["image_file"] = [f"{i:03d}_label_{int(Y100[i])}.png" for i in range(len(Y100))]
pred_df.to_csv(os.path.join(OUTPUT_DIR, "predictions_on_100_images.csv"), index=False)

# Visual sheet of all 100 images with before/after predictions (original crops — no aug in this grid)
fig, axes = plt.subplots(10, 10, figsize=(20, 20))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(x_train_100[i], cmap="gray", vmin=0, vmax=255)
    t = int(Y100[i])
    pb = int(y100_pred_before[i])
    pa = int(y100_pred_after[i])
    cb = "OK" if pb == t else "X"
    ca = "OK" if pa == t else "X"
    ax.set_title(
        f"#{i:03d} true={t} (orig)\n"
        f"model100: pred {pb} {cb}  cf={conf100_before[i]:.2f}\n"
        f"model500: pred {pa} {ca}  cf={conf100_after[i]:.2f}",
        fontsize=5.5,
    )
    ax.axis("off")
plt.suptitle(
    "100 original img/ samples — LeNet on 100 vs LeNet on 500 aug (conf=softmax max prob)",
    fontsize=12,
    fontweight="bold",
)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(OUTPUT_DIR, "predictions_on_100_images.png"), dpi=170, bbox_inches="tight")
plt.close()


# -----------------------------
# 7) Required unique graphs
# -----------------------------
def save_confusion(cm: np.ndarray, title: str, fname: str):
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=170)
    plt.close()


save_confusion(cm_before, "Confusion Matrix (Before Augmentation Training)", "confusion_matrix_before.png")
save_confusion(cm_after, "Confusion Matrix (After Augmentation Training)", "confusion_matrix_after.png")

# Per-digit accuracy bar chart
x = np.arange(10)
width = 0.38
plt.figure(figsize=(10, 5))
plt.bar(x - width / 2, per_digit_acc_before, width=width, label="Before (100 original)")
plt.bar(x + width / 2, per_digit_acc_after, width=width, label="After (500 augmented)")
plt.ylim(0, 1.0)
plt.xticks(x)
plt.xlabel("Digit")
plt.ylabel("Accuracy")
plt.title("Per-Digit Accuracy Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "per_digit_accuracy.png"), dpi=170)
plt.close()

# Augmentation effectiveness score per digit
plt.figure(figsize=(10, 5))
colors = ["green" if v >= 0 else "red" for v in effectiveness_score]
plt.bar(np.arange(10), effectiveness_score, color=colors)
plt.axhline(0, color="black", linewidth=1)
plt.xlabel("Digit")
plt.ylabel("Accuracy Gain (percentage points)")
plt.title("Augmentation Effectiveness Score per Digit")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "augmentation_effectiveness.png"), dpi=170)
plt.close()

# Misclassification pattern network graph (before vs after)
def build_misclass_graph(cm: np.ndarray) -> nx.DiGraph:
    G = nx.DiGraph()
    for i in range(10):
        G.add_node(i)
    for true_d in range(10):
        for pred_d in range(10):
            if true_d != pred_d and cm[true_d, pred_d] > 0:
                G.add_edge(true_d, pred_d, weight=int(cm[true_d, pred_d]))
    return G


G_before = build_misclass_graph(cm_before)
G_after = build_misclass_graph(cm_after)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, G, title in zip(
    axes, [G_before, G_after], ["Misclassification Network (Before)", "Misclassification Network (After)"]
):
    pos = nx.circular_layout(G)
    weights = [G[u][v]["weight"] for u, v in G.edges()] if G.number_of_edges() > 0 else [1]
    if len(weights) > 0:
        w_norm = [1 + (w / max(weights)) * 3 for w in weights]
    else:
        w_norm = []
    nx.draw_networkx_nodes(G, pos, node_color="lightblue", node_size=700, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=10, ax=ax)
    if G.number_of_edges() > 0:
        nx.draw_networkx_edges(
            G, pos, width=w_norm, alpha=0.6, arrows=True, arrowstyle="->", arrowsize=12, ax=ax
        )
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "misclassification_network.png"), dpi=170, bbox_inches="tight")
plt.close()

# Confidence score distribution histogram
plt.figure(figsize=(10, 5))
bins = np.linspace(0, 1, 30)
plt.hist(conf_before, bins=bins, alpha=0.6, label="Before")
plt.hist(conf_after, bins=bins, alpha=0.6, label="After")
plt.xlabel("Prediction Confidence (max softmax)")
plt.ylabel("Count")
plt.title("Confidence Score Distribution")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confidence_distribution.png"), dpi=170)
plt.close()

# Augmentation impact matrix
# For each augmentation and digit: how much augmented-trained model improves over original-trained
# on test images transformed by that augmentation.
impact_matrix = np.zeros((len(augmentations), 10), dtype=np.float32)
subset_n = 3000  # speed-friendly for colab while still meaningful
x_eval = x_test[:subset_n].astype(np.float32)
y_eval = y_test[:subset_n]

for r, (aug_name, aug_fn) in enumerate(augmentations):
    x_aug_eval = np.array([aug_fn(img)[0] for img in x_eval], dtype=np.float32)
    p_b = np.argmax(model_before.predict(prep_x(x_aug_eval), verbose=0), axis=1)
    p_a = np.argmax(model_after.predict(prep_x(x_aug_eval), verbose=0), axis=1)
    for d in range(10):
        idx = np.where(y_eval == d)[0]
        if len(idx) == 0:
            impact_matrix[r, d] = 0.0
        else:
            acc_b = np.mean(p_b[idx] == y_eval[idx])
            acc_a = np.mean(p_a[idx] == y_eval[idx])
            impact_matrix[r, d] = (acc_a - acc_b) * 100.0

plt.figure(figsize=(11, 5))
sns.heatmap(
    impact_matrix,
    annot=True,
    fmt=".1f",
    cmap="RdYlGn",
    center=0,
    xticklabels=list(range(10)),
    yticklabels=[n for n, _ in augmentations],
)
plt.title("Augmentation Impact Matrix (Accuracy Gain in percentage points)")
plt.xlabel("Digit")
plt.ylabel("Augmentation")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "augmentation_impact_matrix.png"), dpi=170)
plt.close()

# Error reduction percentage per digit
plt.figure(figsize=(10, 5))
colors = ["green" if v >= 0 else "red" for v in error_reduction_pct]
plt.bar(np.arange(10), error_reduction_pct, color=colors)
plt.axhline(0, color="black", linewidth=1)
plt.xlabel("Digit")
plt.ylabel("Error Reduction (%)")
plt.title("Error Reduction Percentage per Digit")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "error_reduction.png"), dpi=170)
plt.close()


# -----------------------------
# 8) New findings text (automatic analysis)
# -----------------------------
best_aug_per_digit = {}
for d in range(10):
    r = np.argmax(impact_matrix[:, d])
    best_aug_per_digit[d] = augmentations[r][0]

digit_most_benefit = int(np.argmax(effectiveness_score))
digit_most_confused_after = int(np.argmin(per_digit_acc_after))

# shape-effect relationship heuristic
closed_loop_digits = {0, 6, 8, 9}
line_like_digits = {1, 7}
loop_gain = np.mean(effectiveness_score[list(closed_loop_digits)])
line_gain = np.mean(effectiveness_score[list(line_like_digits)])
if loop_gain > line_gain:
    shape_relation = (
        "Digits with loops (0,6,8,9) gained more on average than line-like digits (1,7), "
        "suggesting deformations help curved topology robustness."
    )
else:
    shape_relation = (
        "Line-like digits (1,7) gained as much or more than loop digits, suggesting alignment "
        "and position normalization dominate in this setup."
    )

findings = []
findings.append("NEW FINDINGS FROM THIS EXPERIMENT")
findings.append("=" * 50)
findings.append("")
findings.append("1) Best augmentation per digit (from impact matrix):")
for d in range(10):
    findings.append(f"   - Digit {d}: {best_aug_per_digit[d]}")
findings.append("")
findings.append(
    f"2) Digit benefiting most from augmentation: Digit {digit_most_benefit} "
    f"(gain={effectiveness_score[digit_most_benefit]:.2f} percentage points)"
)
findings.append(
    f"3) Most confused digit even after augmentation: Digit {digit_most_confused_after} "
    f"(post-aug accuracy={per_digit_acc_after[digit_most_confused_after]:.3f})"
)
findings.append("")
findings.append("4) Shape-effectiveness relationship:")
findings.append(f"   - {shape_relation}")
findings.append("")
findings.append("5) Model-level summary:")
findings.append(
    f"   - Test accuracy before augmentation training: {np.mean(y_pred_before == Ytest):.4f}"
)
findings.append(
    f"   - Test accuracy after augmentation training:  {np.mean(y_pred_after == Ytest):.4f}"
)
findings.append(
    f"   - Mean per-digit error reduction: {np.mean(error_reduction_pct):.2f}%"
)

with open(os.path.join(OUTPUT_DIR, "new_findings.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(findings))


# -----------------------------
# 9) Consolidated evaluation output (all metrics + report + figures copy)
# -----------------------------
EVAL_ROOT = os.path.join("output", "evaluation")
EVAL_FIG = os.path.join(EVAL_ROOT, "figures")
EVAL_MODEL = os.path.join(EVAL_ROOT, "saved_models")
os.makedirs(EVAL_FIG, exist_ok=True)
os.makedirs(EVAL_MODEL, exist_ok=True)

test_acc_before = float(np.mean(y_pred_before == Ytest))
test_acc_after = float(np.mean(y_pred_after == Ytest))
acc_100_before = float(np.mean(y100_pred_before == Y100))
acc_100_after = float(np.mean(y100_pred_after == Y100))

per_digit_df = pd.DataFrame(
    {
        "digit": np.arange(10),
        "test_acc_before": np.round(per_digit_acc_before, 6),
        "test_acc_after": np.round(per_digit_acc_after, 6),
        "effectiveness_pp": np.round(effectiveness_score, 4),
        "error_reduction_pct": np.round(error_reduction_pct, 4),
        "best_augmentation": [best_aug_per_digit[d] for d in range(10)],
    }
)
per_digit_df.to_csv(os.path.join(EVAL_ROOT, "per_digit_metrics.csv"), index=False)

pd.DataFrame(cm_before, index=[f"true_{i}" for i in range(10)], columns=[f"pred_{j}" for j in range(10)]).to_csv(
    os.path.join(EVAL_ROOT, "confusion_matrix_test_before.csv")
)
pd.DataFrame(cm_after, index=[f"true_{i}" for i in range(10)], columns=[f"pred_{j}" for j in range(10)]).to_csv(
    os.path.join(EVAL_ROOT, "confusion_matrix_test_after.csv")
)

impact_df = pd.DataFrame(
    impact_matrix,
    index=[n for n, _ in augmentations],
    columns=[f"digit_{d}" for d in range(10)],
)
impact_df.to_csv(os.path.join(EVAL_ROOT, "augmentation_impact_matrix.csv"))

summary_json = {
    "dataset": {
        "mnist_train_used": 100,
        "mnist_augmented": 500,
        "mnist_test_evaluated": int(len(Ytest)),
        "img_folder": IMG_DIR,
    },
    "models": {
        "path_100_original": os.path.join(MODEL_DIR, "lenet5_100_original.keras"),
        "path_500_augmented": os.path.join(MODEL_DIR, "lenet5_500_augmented.keras"),
    },
    "test_set": {
        "accuracy_before": test_acc_before,
        "accuracy_after": test_acc_after,
        "accuracy_delta": test_acc_after - test_acc_before,
    },
    "selected_100_images": {
        "accuracy_before_model": acc_100_before,
        "accuracy_after_model": acc_100_after,
    },
    "insights": {
        "digit_most_benefit": digit_most_benefit,
        "digit_most_benefit_gain_pp": float(effectiveness_score[digit_most_benefit]),
        "digit_most_confused_after": digit_most_confused_after,
        "post_aug_accuracy_worst_digit": float(per_digit_acc_after[digit_most_confused_after]),
        "shape_relation_summary": shape_relation,
        "mean_per_digit_error_reduction_pct": float(np.mean(error_reduction_pct)),
    },
    "best_augmentation_per_digit": {str(k): v for k, v in best_aug_per_digit.items()},
}

with open(os.path.join(EVAL_ROOT, "evaluation_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(summary_json, f, indent=2)

for mname in ("lenet5_100_original.keras", "lenet5_500_augmented.keras"):
    src_m = os.path.join(MODEL_DIR, mname)
    if os.path.isfile(src_m):
        shutil.copy2(src_m, os.path.join(EVAL_MODEL, mname))

pred_df.to_csv(os.path.join(EVAL_ROOT, "predictions_on_100_images.csv"), index=False)

# Copy all figures + key outputs into output/evaluation/figures
for name in os.listdir(OUTPUT_DIR):
    if name.lower().endswith(".png"):
        shutil.copy2(os.path.join(OUTPUT_DIR, name), os.path.join(EVAL_FIG, name))
shutil.copy2(os.path.join(OUTPUT_DIR, "new_findings.txt"), os.path.join(EVAL_ROOT, "new_findings.txt"))

try:
    per_digit_md = per_digit_df.to_markdown(index=False)
except Exception:
    per_digit_md = "```\n" + per_digit_df.to_string(index=False) + "\n```"

report_md = f"""# Full Evaluation Report — MNIST LeNet-5 + Augmentation

**Generated automatically by `colab_lenet5_mnist_augmentation.py`**

## 1. Data
- 100 training images (10/class) saved under `{IMG_DIR}/`
- 500 augmented training images (100 × 5 augmentations)
- Test evaluation on full MNIST test set ({len(Ytest):,} samples)

## 2. Models
- **Before:** `{summary_json['models']['path_100_original']}` (trained on 100 originals)
- **After:** `{summary_json['models']['path_500_augmented']}` (trained on 500 augmented)

## 3. Overall test accuracy
| Metric | Value |
|--------|------:|
| Test accuracy (before) | {test_acc_before:.6f} |
| Test accuracy (after) | {test_acc_after:.6f} |
| Delta | {test_acc_after - test_acc_before:+.6f} |

## 4. Accuracy on selected 100 images (`img/`)
| Metric | Value |
|--------|------:|
| Before model | {acc_100_before:.6f} |
| After model | {acc_100_after:.6f} |

## 5. Per-digit metrics
See `per_digit_metrics.csv` (also excerpt below).

{per_digit_md}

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
- Digit benefiting most: **{digit_most_benefit}** (gain **{effectiveness_score[digit_most_benefit]:.2f}** percentage points)
- Most confused after augmentation: digit **{digit_most_confused_after}** (accuracy **{per_digit_acc_after[digit_most_confused_after]:.4f}**)
- Shape / stroke note: {shape_relation}

---

*See `new_findings.txt` for the full narrative.*
"""

with open(os.path.join(EVAL_ROOT, "EVALUATION_REPORT.md"), "w", encoding="utf-8") as f:
    f.write(report_md)

index_lines = [
    "output/evaluation/",
    "  EVALUATION_REPORT.md   <- start here",
    "  evaluation_metrics.json",
    "  per_digit_metrics.csv",
    "  confusion_matrix_test_before.csv",
    "  confusion_matrix_test_after.csv",
    "  augmentation_impact_matrix.csv",
    "  predictions_on_100_images.csv",
    "  new_findings.txt",
    "  figures/  (all PNG plots)",
    "  saved_models/  (keras copies)",
    "",
    f"Primary script output folder: {OUTPUT_DIR}/",
]
with open(os.path.join(EVAL_ROOT, "README_INDEX.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(index_lines))

print("\n".join(findings))
print("\nSaved outputs in:", OUTPUT_DIR)
print("Full evaluation bundle:", EVAL_ROOT)
