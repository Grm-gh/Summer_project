"""
EfficientNetB0-based model for Knee Osteoarthritis KL Grade Classification.

Uses EfficientNetB0 pretrained on ImageNet as the feature extraction
backbone, with a custom classification head for 5-class KL grading (0-4).

EfficientNetB0 is the most parameter-efficient model in this project,
achieving competitive accuracy with significantly fewer parameters (~5.3M)
through compound scaling of depth, width, and resolution.

Architecture:
    Input (224,224,3) → EfficientNetB0 (frozen) → GlobalAveragePooling2D →
    Dense(512, relu) → BatchNormalization → Dropout(0.5) →
    Dense(256, relu) → BatchNormalization → Dropout(0.3) →
    Dense(5, softmax)

Total params: ~5.3M (backbone) + classifier head
Reference: Tan & Le, "EfficientNet: Rethinking Model Scaling for
           Convolutional Neural Networks", 2019.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0


def get_model_name():
    """Return the string identifier for this model.

    Returns:
        str: Model name used for logging, saving, and factory lookup.
    """
    return "efficientnet"


def build_model(input_shape=(224, 224, 3), num_classes=5,
                freeze_backbone=True):
    """Build and compile EfficientNetB0-based classification model.

    Constructs an EfficientNetB0 backbone with ImageNet weights followed
    by a custom classification head for KL grade prediction. This is the
    most parameter-efficient architecture, suitable for resource-
    constrained environments.

    Note:
        EfficientNet includes its own preprocessing (scaling to [0, 1]
        is NOT needed — the model handles rescaling internally).

    Args:
        input_shape (tuple): Input image dimensions. Default (224, 224, 3).
        num_classes (int): Number of output classes. Default 5 (KL 0-4).
        freeze_backbone (bool): If True, freeze all backbone layers to
            train only the classification head. Default True.

    Returns:
        tf.keras.Model: Compiled Keras model ready for training.
    """
    # Load EfficientNetB0 backbone without the top classification layers
    backbone = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape
    )

    # Freeze backbone layers if requested (transfer learning phase)
    if freeze_backbone:
        for layer in backbone.layers:
            layer.trainable = False

    # Build classification head
    inputs = backbone.input
    x = layers.GlobalAveragePooling2D(name="gap")(backbone.output)

    x = layers.Dense(512, activation="relu", name="fc1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Dropout(0.5, name="dropout1")(x)

    x = layers.Dense(256, activation="relu", name="fc2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Dropout(0.3, name="dropout2")(x)

    outputs = layers.Dense(num_classes, activation="softmax",
                           name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs,
                  name="efficientnetb0_kl_classifier")

    # Compile with Adam optimizer and categorical crossentropy
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
    return model


def unfreeze_model(model, num_layers_to_unfreeze=20):
    """Unfreeze the last layers of EfficientNetB0 for fine-tuning.

    By default, unfreezes the last 20 layers, which covers the final
    MBConv blocks containing the highest-level feature representations.

    Args:
        model (tf.keras.Model): A compiled EfficientNetB0-based model
            returned by build_model().
        num_layers_to_unfreeze (int): Number of layers to unfreeze
            from the end of the backbone. Default 20.

    Returns:
        tf.keras.Model: Recompiled model with unfrozen layers and a
            reduced learning rate (1e-5) for fine-tuning.
    """
    # First, freeze all layers
    for layer in model.layers:
        layer.trainable = False

    # Unfreeze the last N layers, skipping BatchNorm for stability
    for layer in model.layers[-num_layers_to_unfreeze:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    # Always ensure the classification head is trainable
    for layer in model.layers:
        if layer.name in ("fc1", "fc2", "predictions",
                          "bn1", "bn2", "gap"):
            layer.trainable = True

    # Recompile with a lower learning rate to preserve learned features
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    print(f"\n[EfficientNetB0] Fine-tuning enabled.")
    print(f"Trainable layers: "
          f"{sum(1 for l in model.layers if l.trainable)}")
    print(f"Non-trainable layers: "
          f"{sum(1 for l in model.layers if not l.trainable)}")

    return model
