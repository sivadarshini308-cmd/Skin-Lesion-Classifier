from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from normalization import resnet_normalize

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "dataset" / "processed"   # change if your folder differs

# 1. Find an image (fall back to any image in dataset/)
files = sorted(PROCESSED.rglob("*.jpg")) + sorted(PROCESSED.rglob("*.png"))
if not files:
    files = sorted((ROOT / "dataset").rglob("*.jpg"))
if not files:
    raise FileNotFoundError("No images found inside the dataset folder.")

# 2. Load it. OpenCV reads BGR, so convert to RGB
image = cv2.imread(str(files[0]))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (224, 224))

# 3. Normalize
result = resnet_normalize(image)

# 4. Check the result against the manual calculation
mean_bgr = np.array([103.939, 116.779, 123.68], dtype="float32")
expected = image[..., ::-1].astype("float32") - mean_bgr

print("Image used :", files[0])
print("Before     :", image.shape, image.dtype, image.min(), image.max())
print("After      :", result.shape, result.dtype, result.min(), result.max())
print("Correct?   :", np.allclose(result, expected, atol=0.01))

# 5. Save a picture for your report (undo the normalization to view it)
restored = np.clip((result + mean_bgr)[..., ::-1], 0, 255).astype("uint8")

plt.figure(figsize=(8, 4))
for i, (title, img) in enumerate([("Before", image), ("Restored", restored)], 1):
    plt.subplot(1, 2, i)
    plt.imshow(img)
    plt.title(title)
    plt.axis("off")

(ROOT / "outputs").mkdir(exist_ok=True)
plt.savefig(ROOT / "outputs" / "phase6_normalization.png", bbox_inches="tight")
print("Saved outputs/phase6_normalization.png")