# src/preprocessing.py
# Purpose: the image preprocessing steps (hair removal, color normalization, resize).

import cv2
import numpy as np
from src.config import IMG_SIZE


def remove_hair(img_bgr, kernel_size=17, threshold=20, min_hair_length=30,
                inpaint_radius=3, remove_thick=True):
    """Remove hair using black-hat morphology + inpainting.
    Returns (image_without_hair, hair_mask)."""
    # 1. Grayscale image
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 2. Black-hat: highlights thin DARK structures (hair) on a lighter background
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # 3. Threshold: white pixels = possible hair. Blur first to reduce noise.
    blurred = cv2.GaussianBlur(blackhat, (3, 3), 0)
    _, mask = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)

    # 4. Remove THICK regions (a dark lesion is thick, hair is thin).
    #    "Opening" erases thin lines and keeps only thick blobs.
    #    We then cut the area around those blobs out of the hair mask.
    if remove_thick:
        ellipse13 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        ellipse15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        thick = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse13)
        thick = cv2.dilate(thick, ellipse15)
        mask[thick > 0] = 0

    # 5. Keep only shapes that are long enough to be hair (drops tiny specks).
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    w = stats[:, cv2.CC_STAT_WIDTH]
    h = stats[:, cv2.CC_STAT_HEIGHT]
    longest = np.maximum(w, h)
    keep = longest >= min_hair_length
    keep[0] = False                              # index 0 is the background
    clean_mask = keep[labels].astype(np.uint8) * 255

    # 6. Slightly thicken the mask so hair edges are covered too
    clean_mask = cv2.dilate(clean_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)

    # 7. Inpaint: fill the hair pixels using the surrounding skin colors
    result = cv2.inpaint(img_bgr, clean_mask, inpaint_radius, cv2.INPAINT_TELEA)
    return result, clean_mask


def shades_of_gray(img_bgr, power=6, keep_brightness=True, strength=0.7):
    """Color normalization (Shades of Gray color constancy).
    strength = 1.0 -> full normalization, 0.0 -> no change."""
    img = img_bgr.astype(np.float64)
    original = img.copy()
    original_mean = img.mean()

    # Estimate the color of the light for each channel (Minkowski norm)
    illuminant = np.power(np.mean(np.power(img, power), axis=(0, 1)), 1.0 / power)
    illuminant = illuminant / np.linalg.norm(illuminant)

    # Divide each channel so the light becomes neutral (gray)
    img = img / (illuminant * np.sqrt(3))

    # Put the overall brightness back to what it was, so images don't become pale
    if keep_brightness:
        img = img * (original_mean / img.mean())
    img = np.clip(img, 0, 255)

    # Mix normalized and original colors
    blended = strength * img + (1 - strength) * original
    return np.clip(blended, 0, 255).astype(np.uint8)


def resize_image(img_bgr, size=IMG_SIZE):
    """Resize to size x size. INTER_AREA is best when shrinking images."""
    return cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)


def preprocess_image(img_bgr):
    """Full pipeline: hair removal -> color normalization -> resize."""
    no_hair, _ = remove_hair(img_bgr)
    normalized = shades_of_gray(no_hair)
    return resize_image(normalized)