import os

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


img_path = r"c:\Users\nauma\Downloads\deep class quiz\assign 2\mnist_lenet5_outputs\all_augmentations_comparison.png"

if not os.path.exists(img_path):
    raise FileNotFoundError(f"Image not found: {img_path}")

img = mpimg.imread(img_path)

fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(1, 2, width_ratios=[3.7, 1.3])

ax_img = fig.add_subplot(gs[0, 0])
ax_img.imshow(img)
ax_img.axis("off")
ax_img.set_title("All Augmentations Comparison (MNIST)", fontsize=13, fontweight="bold")

ax_txt = fig.add_subplot(gs[0, 1])
ax_txt.axis("off")

summary = (
    "Augmentations Used\n"
    "-------------------------\n"
    "1) Rotation (-15° to +15°)\n"
    "   Impact: tilt variation;\n"
    "   improves angle robustness.\n\n"
    "2) Translation (-4 to +4 px)\n"
    "   Impact: position variation;\n"
    "   improves off-center handling.\n\n"
    "3) Scaling (0.8x to 1.2x)\n"
    "   Impact: size variation;\n"
    "   improves scale robustness.\n\n"
    "4) Shearing (-0.2 to +0.2)\n"
    "   Impact: slant variation;\n"
    "   improves handwriting slope handling.\n\n"
    "5) Elastic (alpha=15, sigma=3)\n"
    "   Impact: local nonlinear shape changes;\n"
    "   most realistic handwriting variation.\n\n"
    "Label-Preserving Goal:\n"
    "Digit identity remains recognizable\n"
    "after each transformation."
)

ax_txt.text(
    0.02,
    0.98,
    summary,
    ha="left",
    va="top",
    fontsize=10,
    bbox=dict(facecolor="#f7f7f7", edgecolor="#333333", boxstyle="round,pad=0.6"),
)

plt.tight_layout()
plt.savefig(img_path, dpi=170, bbox_inches="tight")
plt.close()

print(f"Updated: {img_path}")
