"""
ResNet50-based model for Knee Osteoarthritis KL Grade Classification.

Uses ResNet50 pretrained on ImageNet as the feature extraction backbone,
with a custom classification head for 5-class KL grading (0-4).

Architecture:
    Input (224,224,3) → ResNet50 (frozen) → GlobalAveragePooling2D →
    Dense(512, relu) → BatchNormalization → Dropout(0.5) →
    Dense(256, relu) → BatchNormalization → Dropout(0.3) →
    Dense(5, softmax)

Total params: ~25.6M (backbone) + classifier head
Reference: He et al., "Deep Residual Learning for Image Recognition", 2016.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50


def get_model_name():
    """Return the string identifier for this model.

    Returns:
        str: Model name used for logging, saving, and factory lookup.
    """
    return "resnet50"


def build_model(input_shape=(224, 224, 3), num_classes=5,
                freeze_backbone=True):
    """Build and compile ResNet50-based classification model.

    Constructs a ResNet50 backbone with ImageNet weights followed by a
    custom classification head for KL grade prediction. Residual
    connections help mitigate vanishing gradients in this deeper network.

    Args:
        input_shape (tuple): Input image dimensions. Default (224, 224, 3).
        num_classes (int): Number of output classes. Default 5 (KL 0-4).
        freeze_backbone (bool): If True, freeze all backbone layers to
            train only the classification head. Default True.

    Returns:
        tf.keras.Model: Compiled Keras model ready for training.
    """
    # Load ResNet50 backbone without the top classification layers
    backbone = ResNet50(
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
                  name="resnet50_kl_classifier")

    # Compile with Adam optimizer and categorical crossentropy
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
    return model


def unfreeze_model(model, num_layers_to_unfreeze=None):
    """Unfreeze the last residual stage of ResNet50 for fine-tuning.

    By default, unfreezes from 'conv5_block1' onwards (Stage 5),
    which contains the highest-level feature representations and is
    safest to fine-tune without catastrophic forgetting.

    Args:
        model (tf.keras.Model): A compiled ResNet50-based model returned
            by build_model().
        num_layers_to_unfreeze (int, optional): Number of layers to
            unfreeze from the end of the backbone. If None, unfreezes
            from conv5_block1 onwards.

    Returns:
        tf.keras.Model: Recompiled model with unfrozen layers and a
            reduced learning rate (1e-5) for fine-tuning.
    """
    if num_layers_to_unfreeze is not None:
        # Unfreeze the last N layers
        for layer in model.layers[-num_layers_to_unfreeze:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True
    else:
        # Unfreeze from conv5_block1 onwards (last residual stage)
        unfreeze = False
        for layer in model.layers:
            if layer.name.startswith("conv5_block1"):
                unfreeze = True
            if unfreeze:
                # Keep BatchNorm layers frozen for stability during
                # fine-tuning (running mean/variance should stay fixed)
                if not isinstance(layer, layers.BatchNormalization):
                    layer.trainable = True

    # Recompile with a lower learning rate to preserve learned features
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    print(f"\n[ResNet50] Fine-tuning enabled.")
    print(f"Trainable layers: "
          f"{sum(1 for l in model.layers if l.trainable)}")
    print(f"Non-trainable layers: "
          f"{sum(1 for l in model.layers if not l.trainable)}")

    return model
