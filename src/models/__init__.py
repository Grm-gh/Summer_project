"""
Model architectures for Knee Osteoarthritis KL Grade Classification.

This package provides four pretrained CNN backbones adapted for 5-class
Kellgren-Lawrence grading via transfer learning from ImageNet:

    - VGG16       (~138M params) — Classic deep CNN
    - ResNet50    (~25.6M params) — Residual connections
    - DenseNet169 (~14.3M params) — Dense connectivity, expected best
    - EfficientNetB0 (~5.3M params) — Compound-scaled, most efficient

Each module exposes:
    - build_model(input_shape, num_classes, freeze_backbone)
    - unfreeze_model(model, num_layers_to_unfreeze)
    - get_model_name()

Usage:
    >>> from src.models import get_model
    >>> builder = get_model("densenet169")
    >>> model = builder.build_model()
    >>> # After initial training, fine-tune:
    >>> builder.unfreeze_model(model)
"""

from src.models import vgg16_model
from src.models import resnet50_model
from src.models import densenet169_model
from src.models import efficientnet_model

# Registry mapping model name strings to their respective modules
_MODEL_REGISTRY = {
    "vgg16": vgg16_model,
    "resnet50": resnet50_model,
    "densenet169": densenet169_model,
    "efficientnet": efficientnet_model,
    # Aliases for convenience
    "efficientnetb0": efficientnet_model,
    "densenet": densenet169_model,
    "resnet": resnet50_model,
}


def get_model(name):
    """Factory function to retrieve a model builder module by name.

    Provides a unified interface for selecting model architectures
    by string name, useful for configuration-driven experiments and
    command-line argument parsing.

    Args:
        name (str): Model identifier string. Supported values:
            - 'vgg16'
            - 'resnet50' (or 'resnet')
            - 'densenet169' (or 'densenet')
            - 'efficientnet' (or 'efficientnetb0')

    Returns:
        module: The model module containing build_model(),
            unfreeze_model(), and get_model_name() functions.

    Raises:
        ValueError: If the model name is not recognized.

    Example:
        >>> builder = get_model("densenet169")
        >>> model = builder.build_model(
        ...     input_shape=(224, 224, 3),
        ...     num_classes=5,
        ...     freeze_backbone=True
        ... )
        >>> print(builder.get_model_name())
        'densenet169'
    """
    name_lower = name.lower().strip()

    if name_lower not in _MODEL_REGISTRY:
        available = sorted(set(
            v.get_model_name() for v in _MODEL_REGISTRY.values()
        ))
        raise ValueError(
            f"Unknown model: '{name}'. "
            f"Available models: {available}"
        )

    return _MODEL_REGISTRY[name_lower]


def list_available_models():
    """List all unique available model names.

    Returns:
        list[str]: Sorted list of canonical model name strings.

    Example:
        >>> from src.models import list_available_models
        >>> print(list_available_models())
        ['densenet169', 'efficientnet', 'resnet50', 'vgg16']
    """
    return sorted(set(
        module.get_model_name()
        for module in _MODEL_REGISTRY.values()
    ))
