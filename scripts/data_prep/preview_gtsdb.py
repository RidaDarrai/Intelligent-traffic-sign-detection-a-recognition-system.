
from pathlib import Path
import random
import cv2
import matplotlib.pyplot as plt

ROOT = Path("data/yolo/gtsdb")
SPLIT = "train"  # Change to val or test if needed

image_dir = ROOT / "images" / SPLIT
label_dir = ROOT / "labels" / SPLIT

images = list(image_dir.glob("*"))
samples = random.sample(images, min(6, len(images)))

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for ax, image_path in zip(axes, samples):
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    h, w = image.shape[:2]
    label_path = label_dir / f"{image_path.stem}.txt"

    if label_path.exists():
        for line in label_path.read_text().splitlines():
            cls, xc, yc, bw, bh = map(float, line.split())

            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)

            cv2.rectangle(
                image, (x1, y1), (x2, y2), (255, 0, 0), 2
            )

    ax.imshow(image)
    ax.set_title(image_path.name)
    ax.axis("off")

for ax in axes[len(samples):]:
    ax.axis("off")

plt.tight_layout()
plt.show()
