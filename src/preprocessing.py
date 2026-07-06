"""
preprocessing.py – Image preprocessing pipeline for Knee OA Detection.

Implements CLAHE contrast enhancement, resizing, normalization, and
batch preprocessing. All functions work with OpenCV (BGR) format internally
and output NumPy arrays suitable for TensorFlow models.

Preprocessing Pipeline:
    Raw X-ray → Grayscale → CLAHE → Resize (224×224) → Normalize [0,1] → 3-channel
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

    CLAHE enhances local contrast in X-ray images, making subtle
    features like joint space narrowing and osteophytes more visible.

    Args:
        image (np.ndarray): Input image (grayscale or BGR).
        clip_limit (float): Threshold for contrast limiting. Default 2.0.
        tile_grid_size (tuple): Size of grid for histogram equalization.
            Default (8, 8).

    Returns:
        np.ndarray: CLAHE-enhanced grayscale image.
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced = clahe.apply(gray)
    return enhanced


def resize_image(image, target_size=(224, 224)):
    """Resize image to target dimensions.

    Uses INTER_AREA for downscaling (better quality) and INTER_LINEAR
    for upscaling.

    Args:
        image (np.ndarray): Input image.
        target_size (tuple): Target (height, width). Default (224, 224).

    Returns:
        np.ndarray: Resized image.
    """
    h, w = image.shape[:2]
    th, tw = target_size
    interpolation = cv2.INTER_AREA if (h > th or w > tw) else cv2.INTER_LINEAR
    return cv2.resize(image, (tw, th), interpolation=interpolation)


def normalize_image(image):
    """Normalize pixel values to [0, 1] range.

    Args:
        image (np.ndarray): Input image with pixel values in [0, 255].

    Returns:
        np.ndarray: Normalized image with values in [0.0, 1.0] (float32).
    """
    return image.astype(np.float32) / 255.0


def preprocess_image(image_path, target_size=(224, 224),
                     clip_limit=2.0, tile_grid_size=(8, 8)):
    """Full preprocessing pipeline for a single X-ray image.

    Pipeline: Read → CLAHE → Resize → Normalize → 3-channel

    Args:
        image_path (str or Path): Path to the input image.
        target_size (tuple): Target (height, width). Default (224, 224).
        clip_limit (float): CLAHE clip limit. Default 2.0.
        tile_grid_size (tuple): CLAHE tile grid size. Default (8, 8).

    Returns:
        np.ndarray: Preprocessed image with shape (H, W, 3) and
            values in [0.0, 1.0].

    Raises:
        FileNotFoundError: If image_path does not exist.
        ValueError: If the image cannot be read.
    """
    image_path = str(image_path)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    # Apply CLAHE
    enhanced = apply_clahe(image, clip_limit, tile_grid_size)

    # Resize
    resized = resize_image(enhanced, target_size)

    # Normalize to [0, 1]
    normalized = normalize_image(resized)

    # Convert grayscale to 3-channel (required for ImageNet-pretrained models)
    if len(normalized.shape) == 2:
        normalized = np.stack([normalized] * 3, axis=-1)

    return normalized


def preprocess_dataset(input_dir, output_dir, target_size=(224, 224),
                       clip_limit=2.0, tile_grid_size=(8, 8)):
    """Batch preprocess an entire dataset of knee X-rays.

    Expects directory structure: input_dir/{0,1,2,3,4}/*.png
    Creates same structure under output_dir with preprocessed images.

    Args:
        input_dir (str or Path): Root directory with grade subfolders.
        output_dir (str or Path): Output directory for preprocessed images.
        target_size (tuple): Target (height, width). Default (224, 224).
        clip_limit (float): CLAHE clip limit. Default 2.0.
        tile_grid_size (tuple): CLAHE tile grid size. Default (8, 8).

    Returns:
        dict: Statistics with keys 'total', 'success', 'failed',
            and 'per_class' counts.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    stats = {"total": 0, "success": 0, "failed": 0, "per_class": {}}

    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}

    for grade_dir in sorted(input_dir.iterdir()):
        if not grade_dir.is_dir():
            continue

        grade = grade_dir.name
        out_grade_dir = output_dir / grade
        out_grade_dir.mkdir(parents=True, exist_ok=True)

        images = [f for f in grade_dir.iterdir()
                  if f.suffix.lower() in image_extensions]
        stats["per_class"][grade] = len(images)

        print(f"Processing Grade {grade}: {len(images)} images...")

        for img_path in tqdm(images, desc=f"Grade {grade}"):
            stats["total"] += 1
            try:
                processed = preprocess_image(
                    img_path, target_size, clip_limit, tile_grid_size
                )
                # Save as PNG (lossless)
                save_path = out_grade_dir / img_path.name
                # Convert back to uint8 for saving
                save_img = (processed * 255).astype(np.uint8)
                cv2.imwrite(str(save_path), save_img)
                stats["success"] += 1
            except Exception as e:
                print(f"  Failed: {img_path.name} – {e}")
                stats["failed"] += 1

    print(f"\nPreprocessing complete: {stats['success']}/{stats['total']} "
          f"images processed ({stats['failed']} failed)")
    return stats


def visualize_preprocessing(image_path, target_size=(224, 224),
                            clip_limit=2.0, tile_grid_size=(8, 8),
                            save_path=None):
    """Visualize the preprocessing pipeline stages for a single image.

    Shows side-by-side: Original → CLAHE → Final preprocessed.

    Args:
        image_path (str or Path): Path to the input image.
        target_size (tuple): Target (height, width). Default (224, 224).
        clip_limit (float): CLAHE clip limit. Default 2.0.
        tile_grid_size (tuple): CLAHE tile grid size. Default (8, 8).
        save_path (str or Path, optional): If provided, saves the figure.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe_img = apply_clahe(image, clip_limit, tile_grid_size)
    final = preprocess_image(image_path, target_size, clip_limit, tile_grid_size)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Original (Grayscale)", fontsize=13, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(clahe_img, cmap="gray")
    axes[1].set_title("After CLAHE Enhancement", fontsize=13, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(final)
    axes[2].set_title(f"Final ({target_size[0]}×{target_size[1]}, normalized)",
                      fontsize=13, fontweight="bold")
    axes[2].axis("off")

    plt.suptitle("Preprocessing Pipeline", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"Saved visualization to {save_path}")
    plt.show()
