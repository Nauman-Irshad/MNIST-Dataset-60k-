import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import load_model


BASE_DIR = r"C:\Users\nauma\Downloads\deep class quiz\assign 2"
OUTPUT_DIR = r"C:\Users\nauma\Downloads\deep class quiz\assign 2\all done deep assogn 2\img assign 2"
MODEL_BEFORE = os.path.join(BASE_DIR, "model", "lenet5_100_original.keras")
MODEL_AFTER = os.path.join(BASE_DIR, "model", "lenet5_500_augmented.keras")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def prepare_test_data():
    (_, _), (x_test, y_test) = mnist.load_data()
    x_test = x_test.astype("float32") / 255.0
    x_test = np.expand_dims(x_test, axis=-1)
    return x_test, y_test


def compute_confusion_matrix(model_path, x_test, y_test):
    model = load_model(model_path)
    probs = model.predict(x_test, verbose=0)
    preds = np.argmax(probs, axis=1)
    cm = tf.math.confusion_matrix(y_test, preds, num_classes=10).numpy()
    acc = float((preds == y_test).mean())
    return cm, acc


def plot_single_matrix(cm, title, out_path):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Greys")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(10))

    for i in range(10):
        for j in range(10):
            val = int(cm[i, j])
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center", fontsize=7)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=320)
    plt.close(fig)


def plot_before_after(cm_before, cm_after, acc_before, acc_after, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    mats = [cm_before, cm_after]
    titles = [
        f"Before Augmentation Training\nAccuracy: {acc_before:.4f}",
        f"After Augmentation Training\nAccuracy: {acc_after:.4f}",
    ]

    for ax, cm, title in zip(axes, mats, titles):
        im = ax.imshow(cm, cmap="Greys")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(np.arange(10))
        ax.set_yticks(np.arange(10))
        for i in range(10):
            for j in range(10):
                val = int(cm[i, j])
                if val > 0 and (i == j or val >= np.max(cm[i]) * 0.25):
                    ax.text(j, i, str(val), ha="center", va="center", fontsize=6)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle("MNIST Confusion Matrices: Before vs After Augmentation", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=320)
    plt.close(fig)


def main():
    x_test, y_test = prepare_test_data()
    cm_before, acc_before = compute_confusion_matrix(MODEL_BEFORE, x_test, y_test)
    cm_after, acc_after = compute_confusion_matrix(MODEL_AFTER, x_test, y_test)

    plot_single_matrix(
        cm_before,
        f"Confusion Matrix (Before Augmentation) - Acc: {acc_before:.4f}",
        os.path.join(OUTPUT_DIR, "confusion_matrix_before.png"),
    )
    plot_single_matrix(
        cm_after,
        f"Confusion Matrix (After Augmentation) - Acc: {acc_after:.4f}",
        os.path.join(OUTPUT_DIR, "confusion_matrix_after.png"),
    )
    plot_before_after(
        cm_before,
        cm_after,
        acc_before,
        acc_after,
        os.path.join(OUTPUT_DIR, "confusion_matrix_before_after.png"),
    )

    print(f"Saved matrices in: {OUTPUT_DIR}")
    print(f"Before accuracy: {acc_before:.4f}")
    print(f"After accuracy:  {acc_after:.4f}")


if __name__ == "__main__":
    main()
