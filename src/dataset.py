"""
dataset.py – Data loading, augmentation, and analysis for Knee OA Detection.

Provides functions to create TensorFlow data generators with appropriate
augmentation for training, and utility functions for dataset exploration
including class distribution analysis and sample visualization.

Expected directory structure:
    data_dir/
        0/   (KL Grade 0 - Normal)
        1/   (KL Grade 1 - Doubtful)
        2/   (KL Grade 2 - Mild)
        3/   (KL Grade 3 - Moderate)
        4/   (KL Grade 4 - Severe)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# Class names for KL grading
CLASS_NAMES = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]


def get_class_weights(y_train):
    """Compute class weights to handle imbalanced data.

    Uses sklearn's compute_class_weight with 'balanced' strategy to
    assign higher weights to underrepresented classes.

    Args:
        y_train (np.ndarray): Array of class labels (integers 0-4).
            If one-hot encoded, will be converted to integer labels.

    Returns:
        dict: Mapping of class index to weight, e.g. {0: 0.5, 1: 2.3, ...}.
    """
    # Handle one-hot encoded labels
    if len(y_train.shape) > 1:
        y_train = np.argmax(y_train, axis=1)

    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes.astype(int), weights))

    print("Class weights (balanced):")
    for cls, weight in class_weights.items():
        print(f"  Grade {cls}: {weight:.4f}")

    return class_weights


def create_data_generators(data_dir, img_size=224, batch_size=32,
                           val_split=0.15, seed=42):
    """Create training and validation data generators with augmentation.

    Training data is augmented with rotation, shifts, flips, and zoom.
    Validation data is only rescaled (no augmentation).

    Args:
        data_dir (str or Path): Root directory with grade subfolders.
        img_size (int): Target image dimension (square). Default 224.
        batch_size (int): Batch size for generators. Default 32.
        val_split (float): Fraction of data for validation. Default 0.15.
        seed (int): Random seed for reproducibility. Default 42.

    Returns:
        tuple: (train_generator, val_generator) – Keras DirectoryIterators
            yielding (batch_images, batch_labels) where labels are one-hot.
    """
    # Training generator with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode="nearest",
        validation_split=val_split
    )

    # Validation generator – rescaling only
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=val_split
    )

    target_size = (img_size, img_size)

    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        seed=seed,
        shuffle=True
    )

    val_generator = val_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        seed=seed,
        shuffle=False
    )

    print(f"\nDataset Summary:")
    print(f"  Training samples:   {train_generator.samples}")
    print(f"  Validation samples: {val_generator.samples}")
    print(f"  Image size:         {target_size}")
    print(f"  Batch size:         {batch_size}")
    print(f"  Classes:            {train_generator.class_indices}")

    return train_generator, val_generator


def create_test_generator(test_dir, img_size=224, batch_size=32):
    """Create a test data generator without augmentation.

    Args:
        test_dir (str or Path): Directory with grade subfolders for testing.
        img_size (int): Target image dimension. Default 224.
        batch_size (int): Batch size. Default 32.

    Returns:
        DirectoryIterator: Test generator yielding (images, labels).
    """
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False  # Important: keep order for evaluation
    )

    print(f"Test samples: {test_generator.samples}")
    return test_generator


def get_dataset_stats(data_dir):
    """Print and return dataset class distribution statistics.

    Args:
        data_dir (str or Path): Root directory with grade subfolders.

    Returns:
        dict: Mapping of class name to image count.
    """
    data_dir = Path(data_dir)
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}

    stats = {}
    total = 0

    print(f"\n{'='*50}")
    print(f"Dataset Statistics: {data_dir}")
    print(f"{'='*50}")

    for grade_dir in sorted(data_dir.iterdir()):
        if not grade_dir.is_dir():
            continue
        count = sum(1 for f in grade_dir.iterdir()
                    if f.suffix.lower() in image_extensions)
        grade = grade_dir.name
        stats[grade] = count
        total += count
        print(f"  Grade {grade}: {count:>6} images "
              f"({count/max(total, 1)*100:>5.1f}%)")

    print(f"{'─'*50}")
    print(f"  Total:    {total:>6} images")
    print(f"{'='*50}")

    return stats


def plot_class_distribution(data_dir, save_path=None):
    """Plot a bar chart of class distribution.

    Args:
        data_dir (str or Path): Root directory with grade subfolders.
        save_path (str or Path, optional): If provided, saves the figure.
    """
    stats = get_dataset_stats(data_dir)

    fig, ax = plt.subplots(figsize=(10, 6))

    grades = list(stats.keys())
    counts = list(stats.values())
    colors = sns.color_palette("viridis", len(grades))

    bars = ax.bar(grades, counts, color=colors, edgecolor="black",
                  linewidth=0.8)

    # Add count labels on bars
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                str(count), ha="center", va="bottom", fontweight="bold",
                fontsize=11)

    ax.set_xlabel("KL Grade", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Images", fontsize=13, fontweight="bold")
    ax.set_title("Dataset Class Distribution (KL Grades)",
                 fontsize=15, fontweight="bold")

    # Add grade descriptions
    descriptions = ["Normal", "Doubtful", "Mild", "Moderate", "Severe"]
    ax.set_xticks(range(len(grades)))
    ax.set_xticklabels([f"Grade {g}\n({d})" for g, d in
                        zip(grades, descriptions[:len(grades)])],
                       fontsize=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    if save_path:
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"Saved plot to {save_path}")
    plt.show()


def plot_sample_images(data_dir, n_per_class=3, save_path=None):
    """Display a grid of sample images from each KL grade.

    Args:
        data_dir (str or Path): Root directory with grade subfolders.
        n_per_class (int): Number of sample images per class. Default 3.
        save_path (str or Path, optional): If provided, saves the figure.
    """
    import cv2

    data_dir = Path(data_dir)
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}

    grade_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    n_classes = len(grade_dirs)

    fig, axes = plt.subplots(n_classes, n_per_class,
                             figsize=(4 * n_per_class, 4 * n_classes))

    descriptions = {
        "0": "Normal", "1": "Doubtful", "2": "Mild",
        "3": "Moderate", "4": "Severe"
    }

    for row, grade_dir in enumerate(grade_dirs):
        grade = grade_dir.name
        images = sorted([f for f in grade_dir.iterdir()
                         if f.suffix.lower() in image_extensions])

        for col in range(n_per_class):
            ax = axes[row, col] if n_classes > 1 else axes[col]

            if col < len(images):
                img = cv2.imread(str(images[col]))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img)
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        transform=ax.transAxes, fontsize=14)

            ax.axis("off")

            if col == 0:
                desc = descriptions.get(grade, "")
                ax.set_ylabel(f"Grade {grade}\n({desc})",
                              fontsize=12, fontweight="bold",
                              rotation=0, labelpad=80, va="center")
                ax.yaxis.set_visible(True)
                ax.set_yticks([])

    plt.suptitle("Sample Knee X-ray Images by KL Grade",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"Saved sample grid to {save_path}")
    plt.show()
