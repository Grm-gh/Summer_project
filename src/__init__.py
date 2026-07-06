"""
src – Knee Osteoarthritis Detection source package.

Convenience imports so that callers can write::

    from src import preprocess_image, create_data_generators
"""

from src.preprocessing import (
    apply_clahe,
    resize_image,
    normalize_image,
    preprocess_image,
    preprocess_dataset,
    visualize_preprocessing,
)

from src.dataset import (
    get_class_weights,
    create_data_generators,
    create_test_generator,
    get_dataset_stats,
    plot_class_distribution,
    plot_sample_images,
)

__all__ = [
    # preprocessing
    "apply_clahe",
    "resize_image",
    "normalize_image",
    "preprocess_image",
    "preprocess_dataset",
    "visualize_preprocessing",
    # dataset
    "get_class_weights",
    "create_data_generators",
    "create_test_generator",
    "get_dataset_stats",
    "plot_class_distribution",
    "plot_sample_images",
]
