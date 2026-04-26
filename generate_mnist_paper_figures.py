import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tensorflow.keras.datasets import mnist
from torchvision import transforms


OUTPUT_DIR = r"C:\Users\nauma\Downloads\deep class quiz\assign 2\all done deep assogn 2\img assign 2"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def to_pil(img):
    return Image.fromarray(img.astype("uint8"), mode="L")


def rotate(img, degree=15):
    t = transforms.RandomRotation(degrees=degree)
    return np.array(t(to_pil(img)))


def translate(img, translate=(0.1, 0.1)):
    t = transforms.RandomAffine(degrees=0, translate=translate)
    return np.array(t(to_pil(img)))


def scale(img, scale_rng=(0.85, 1.15)):
    t = transforms.RandomAffine(degrees=0, scale=scale_rng)
    return np.array(t(to_pil(img)))


def shear(img, shear_deg=10):
    t = transforms.RandomAffine(degrees=0, shear=shear_deg)
    return np.array(t(to_pil(img)))


def add_noise(img, mean=0, std=25):
    noise = np.random.normal(mean, std, img.shape)
    return np.clip(img + noise, 0, 255).astype("uint8")


def save_class_distribution(train_labels):
    counts = np.bincount(train_labels, minlength=10)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(np.arange(10), counts, color="black", edgecolor="black")
    ax.set_title("MNIST Class Distribution (Training Set)")
    ax.set_xlabel("Digit")
    ax.set_ylabel("Count")
    ax.set_xticks(np.arange(10))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "mnist_class_distribution.png"), dpi=300)
    plt.close(fig)


def save_sample_grid(train_images, train_labels):
    fig, axes = plt.subplots(10, 10, figsize=(12, 12))
    for digit in range(10):
        idx = np.where(train_labels == digit)[0][:10]
        for j in range(10):
            axes[digit, j].imshow(train_images[idx[j]], cmap="gray")
            axes[digit, j].axis("off")
            if j == 0:
                axes[digit, j].set_title(f"{digit}", fontsize=10, pad=2)
    fig.suptitle("MNIST Sample Grid (10 digits x 10 examples)", fontsize=14, y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "mnist_sample_grid_10x10.png"), dpi=300)
    plt.close(fig)


def save_mean_digits(train_images, train_labels):
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    for digit in range(10):
        mean_img = train_images[train_labels == digit].mean(axis=0)
        ax = axes[digit // 5, digit % 5]
        ax.imshow(mean_img, cmap="gray")
        ax.set_title(f"Mean Digit {digit}")
        ax.axis("off")
    fig.suptitle("Average Prototype per MNIST Class", fontsize=14, y=0.98)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "mnist_mean_digit_prototypes.png"), dpi=300)
    plt.close(fig)


def save_augmentation_panel(train_images, train_labels, digit=7):
    idx = np.where(train_labels == digit)[0][0]
    original = train_images[idx]
    images = [
        original,
        rotate(original, 15),
        translate(original, (0.1, 0.1)),
        scale(original, (0.85, 1.15)),
        shear(original, 10),
        add_noise(original, 0, 25),
    ]
    titles = ["Original", "Rotation", "Translation", "Scaling", "Shear", "Gaussian Noise"]
    fig, axes = plt.subplots(1, 6, figsize=(16, 3.5))
    for i, ax in enumerate(axes):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(titles[i], fontsize=10)
        ax.axis("off")
    fig.suptitle(f"Label-Preserving Augmentations for Digit {digit}", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "mnist_augmentation_panel_digit7.png"), dpi=320, bbox_inches="tight")
    plt.close(fig)


def save_intensity_histogram(train_images):
    pixels = train_images.reshape(-1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(pixels, bins=50, color="black", edgecolor="white")
    ax.set_title("Pixel Intensity Distribution (MNIST)")
    ax.set_xlabel("Pixel value")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "mnist_pixel_intensity_histogram.png"), dpi=300)
    plt.close(fig)


def save_stroke_density_boxplot(train_images, train_labels):
    # Count "ink" pixels (non-zero threshold) per image.
    threshold = 20
    ink_pixels = (train_images > threshold).sum(axis=(1, 2))
    data = [ink_pixels[train_labels == d] for d in range(10)]
    fig, ax = plt.subplots(figsize=(11, 5))
    bp = ax.boxplot(data, patch_artist=True, showfliers=False)
    for box in bp["boxes"]:
        box.set(facecolor="#dddddd", edgecolor="black")
    ax.set_title("Stroke Density by Digit Class")
    ax.set_xlabel("Digit")
    ax.set_ylabel("Non-zero pixels per image")
    ax.set_xticklabels([str(i) for i in range(10)])
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "mnist_stroke_density_boxplot.png"), dpi=300)
    plt.close(fig)


def main():
    (train_images, train_labels), _ = mnist.load_data()
    save_class_distribution(train_labels)
    save_sample_grid(train_images, train_labels)
    save_mean_digits(train_images, train_labels)
    save_augmentation_panel(train_images, train_labels, digit=7)
    save_intensity_histogram(train_images)
    save_stroke_density_boxplot(train_images, train_labels)
    print(f"Saved extra MNIST figures to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
