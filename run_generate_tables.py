import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import textwrap
from matplotlib.patches import Rectangle
from PIL import Image

warnings.filterwarnings("ignore")

print("LOADING MNIST DATASET...")
from tensorflow.keras.datasets import mnist

(train_images, train_labels), _ = mnist.load_data()
print("MNIST loaded successfully")

output_dir = r"C:\Users\nauma\Downloads\deep class quiz\assign 2\all done deep assogn 2\img assign 2"
os.makedirs(output_dir, exist_ok=True)
A4_LANDSCAPE_FIGSIZE = (11.69, 8.27)


def to_pil(img):
    return Image.fromarray(img.astype("uint8"), mode="L")


def rotation_augmentation(img, degree=15):
    from torchvision import transforms
    transform = transforms.RandomRotation(degrees=degree)
    return np.array(transform(to_pil(img)))


def translation_augmentation(img, translate=(0.1, 0.1)):
    from torchvision import transforms
    transform = transforms.RandomAffine(degrees=0, translate=translate)
    return np.array(transform(to_pil(img)))


def scaling_augmentation(img, scale=(0.85, 1.15)):
    from torchvision import transforms
    transform = transforms.RandomAffine(degrees=0, scale=scale)
    return np.array(transform(to_pil(img)))


def shear_augmentation(img, shear=10):
    from torchvision import transforms
    transform = transforms.RandomAffine(degrees=0, shear=shear)
    return np.array(transform(to_pil(img)))


def gaussian_noise_augmentation(img, mean=0, std=25):
    noise = np.random.normal(mean, std, img.shape)
    noisy_img = img + noise
    return np.clip(noisy_img, 0, 255).astype("uint8")


def draw_table(
    fig,
    ax,
    digit_value,
    original,
    augmented,
    aug_names,
    aug_descs,
    out_path,
    show_student_info=False,
):
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    table_left = 0.015
    table_right = 0.985
    table_top = 0.96
    table_bottom = 0.04
    table_width = table_right - table_left
    table_height = table_top - table_bottom

    headers = ["No", "Augmentation Type", "Augmentation Description", "Original Image", "Image after Augmentation"]
    # Wider description and image columns for better readability.
    col_width_ratios = [0.07, 0.17, 0.31, 0.22, 0.23]
    col_edges = [table_left]
    for ratio in col_width_ratios:
        col_edges.append(col_edges[-1] + ratio * table_width)
    col_centers = [(col_edges[i] + col_edges[i + 1]) / 2 for i in range(len(headers))]

    n_rows = 6  # header + 5 data rows
    row_h = table_height / n_rows
    row_edges = [table_top - i * row_h for i in range(n_rows + 1)]

    display_headers = [
        "No",
        "Augmentation Type",
        "Augmentation Description",
        "Original Image",
        "Image after\nAugmentation",
    ]
    for i, header in enumerate(display_headers):
        # Plain white header cells for black-and-white style.
        header_cell = Rectangle(
            (col_edges[i], row_edges[1]),
            col_edges[i + 1] - col_edges[i],
            row_h,
            facecolor="white",
            edgecolor="none",
            transform=fig.transFigure,
            zorder=0.2,
        )
        ax.add_patch(header_cell)
        ax.text(
            col_centers[i],
            (row_edges[0] + row_edges[1]) / 2,
            header,
            transform=fig.transFigure,
            fontsize=10.8,
            fontweight="bold",
            ha="center",
            va="center",
        )

    for row_idx in range(5):
        y_center = (row_edges[row_idx + 1] + row_edges[row_idx + 2]) / 2

        # Plain numbering (no circles).
        ax.text(
            col_centers[0],
            y_center,
            str(row_idx + 1),
            transform=fig.transFigure,
            fontsize=11,
            ha="center",
            va="center",
            fontweight="bold",
        )
        ax.text(
            col_centers[1],
            y_center,
            aug_names[row_idx],
            transform=fig.transFigure,
            fontsize=11,
            ha="center",
            va="center",
            fontweight="bold",
        )

        # More prominent description text.
        wrapped = textwrap.wrap(aug_descs[row_idx], width=34)
        desc_text = "\n".join(wrapped[:5])
        ax.text(
            col_edges[2] + 0.014,
            row_edges[row_idx + 1] - 0.012,
            desc_text,
            transform=fig.transFigure,
            fontsize=12.0,
            ha="left",
            va="top",
            color="black",
            fontweight="bold",
            linespacing=1.14,
        )

        row_top = row_edges[row_idx + 1]
        row_bottom = row_edges[row_idx + 2]
        row_height = row_top - row_bottom

        # Bigger images.
        orig_col_w = col_edges[4] - col_edges[3]
        aug_col_w = col_edges[5] - col_edges[4]
        img_h = row_height * 0.80
        img_w_orig = min(orig_col_w * 0.82, img_h * 0.92)
        img_w_aug = min(aug_col_w * 0.82, img_h * 0.92)
        img_y = row_bottom + (row_height - img_h) / 2

        orig_x = col_edges[3] + (orig_col_w - img_w_orig) / 2
        img_ax = fig.add_axes([orig_x, img_y, img_w_orig, img_h], zorder=2)
        img_ax.imshow(original, cmap="gray")
        img_ax.axis("off")

        aug_x = col_edges[4] + (aug_col_w - img_w_aug) / 2
        img_ax2 = fig.add_axes([aug_x, img_y, img_w_aug, img_h], zorder=2)
        img_ax2.imshow(augmented[row_idx], cmap="gray")
        img_ax2.axis("off")

    # Draw full blocked cell borders so each cell is clearly closed.
    for r in range(n_rows):
        y_top = row_edges[r]
        y_bottom = row_edges[r + 1]
        for c in range(len(headers)):
            x_left = col_edges[c]
            cell_w = col_edges[c + 1] - x_left
            cell_h = y_top - y_bottom
            cell_rect = Rectangle(
                (x_left, y_bottom),
                cell_w,
                cell_h,
                fill=False,
                edgecolor="black",
                linewidth=1.8 if r == 0 else 1.4,
                transform=fig.transFigure,
                zorder=9,
            )
            ax.add_patch(cell_rect)

    border = Rectangle(
        (table_left, table_bottom),
        table_width,
        table_height,
        fill=False,
        edgecolor="black",
        linewidth=2.8,
        transform=fig.transFigure,
        zorder=10,
    )
    ax.add_patch(border)

    plt.savefig(out_path, dpi=360, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def save_main_table():
    digit = 7
    indices = np.where(train_labels == digit)[0]
    original_img = train_images[indices[0]].copy()

    rotation_deg = 12
    augmented = [
        rotation_augmentation(original_img, degree=rotation_deg),
        translation_augmentation(original_img),
        scaling_augmentation(original_img),
        shear_augmentation(original_img),
        gaussian_noise_augmentation(original_img),
    ]
    aug_names = [f"Rotation (+-{rotation_deg} deg)", "Translation (+-4 px)", "Scaling (+-15%)", "Shear (+-10 deg)", "Gaussian Noise"]
    aug_descs = [
        "Rotate the digit by up to 12 degrees left or right. A '7' still maintains its characteristic horizontal top bar and diagonal stroke, so class identity is preserved.",
        "Shift the digit horizontally and vertically by up to 4 pixels. A shifted '7' still retains the distinct top bar and diagonal line, which are key recognition cues.",
        "Zoom in or out by 15%. Size changes, but geometric structure remains clear; the stroke pattern and relative layout are still consistent with digit '7'.",
        "Apply a shear transformation (slant) up to about 10 degrees. The writing style changes slightly, while the core shape and readability remain intact.",
        "Add Gaussian noise (mean=0, std=25). Texture becomes grainy, but major edges and stroke topology remain visible for correct label interpretation.",
    ]
    out_path = os.path.join(output_dir, "augmentation_table.png")

    fig, ax = plt.subplots(1, 1, figsize=A4_LANDSCAPE_FIGSIZE)
    draw_table(
        fig,
        ax,
        digit,
        original_img,
        augmented,
        aug_names,
        aug_descs,
        out_path,
        show_student_info=False,
    )


def create_table_for_digit(digit_value):
    indices = np.where(train_labels == digit_value)[0]
    if len(indices) == 0:
        print(f"Digit {digit_value} not found")
        return

    original = train_images[indices[0]].copy()

    aug_funcs = [
        rotation_augmentation,
        translation_augmentation,
        scaling_augmentation,
        shear_augmentation,
        gaussian_noise_augmentation,
    ]
    rotation_deg = 15
    aug_names = [f"Rotation (+-{rotation_deg} deg)", "Translation (+-4 px)", "Scaling (+-15%)", "Shear (+-10 deg)", "Gaussian Noise"]
    if digit_value == 8:
        rotation_deg = 20
        # Slightly stronger settings for the 2nd table.
        augmented = [
            rotation_augmentation(original, degree=20),
            translation_augmentation(original, translate=(0.12, 0.12)),
            scaling_augmentation(original, scale=(0.80, 1.20)),
            shear_augmentation(original, shear=12),
            gaussian_noise_augmentation(original, std=30),
        ]
        aug_names = [f"Rotation (+-{rotation_deg} deg)", "Translation (+-5 px)", "Scaling (+-20%)", "Shear (+-12 deg)", "Gaussian Noise (std=30)"]
        aug_descs = [
            "An '8' rotated by up to 20 degrees remains recognizable because both loops are still visible and connected in the expected stacked pattern.",
            "Translation up to roughly 12% shifts position in the frame, but the two-loop topology remains unchanged and easy to identify.",
            "Scaling in the 0.80x to 1.20x range changes size only; loop proportions and closure are still consistent with digit '8'.",
            "Shear up to about 12 degrees slants the symbol, yet the dual-loop structure is preserved so class identity remains stable.",
            "Gaussian noise (std=30) adds distortion, but loop boundaries are still present and the digit remains visually interpretable as '8'.",
        ]
    elif digit_value == 0:
        rotation_deg = 18
        augmented = [
            rotation_augmentation(original, degree=rotation_deg),
            translation_augmentation(original, translate=(0.10, 0.10)),
            scaling_augmentation(original, scale=(0.85, 1.15)),
            shear_augmentation(original, shear=10),
            gaussian_noise_augmentation(original, std=25),
        ]
        aug_names = [f"Rotation (+-{rotation_deg} deg)", "Translation (+-4 px)", "Scaling (+-15%)", "Shear (+-10 deg)", "Gaussian Noise (std=25)"]
        aug_descs = [
            "A '0' rotated about 18 degrees still maintains its closed oval contour, which is the primary identifying feature.",
            "Translation shifts location only; it does not break the closed loop, so the digit remains recognizable as '0'.",
            "Scaling changes apparent size while preserving oval geometry and stroke continuity.",
            "Shear makes the shape slightly elliptical, but the single closed loop remains clearly visible.",
            "Gaussian noise adds grain, yet the continuous boundary and enclosed interior are still distinguishable.",
        ]
    else:
        augmented = [func(original) for func in aug_funcs]
        aug_descs = [
            f"Rotate by up to 15 degrees; '{digit_value}' shape remains recognizable.",
            f"Shift by up to 4 pixels; '{digit_value}' remains recognizable.",
            f"Scale by about 15%; '{digit_value}' structure remains intact.",
            f"Apply shear up to 10 degrees; '{digit_value}' remains legible.",
            f"Add Gaussian noise; '{digit_value}' pattern remains visible.",
        ]
    out_path = os.path.join(output_dir, f"augmentation_table_digit_{digit_value}.png")
    fig, ax = plt.subplots(1, 1, figsize=A4_LANDSCAPE_FIGSIZE)
    draw_table(
        fig,
        ax,
        digit_value,
        original,
        augmented,
        aug_names,
        aug_descs,
        out_path,
        show_student_info=False,
    )


if __name__ == "__main__":
    save_main_table()
    create_table_for_digit(8)
    create_table_for_digit(0)
    print(f"All tables saved in: {output_dir}")
