"""
DenseNet169-based model for Knee Osteoarthritis KL Grade Classification.

Uses DenseNet169 pretrained on ImageNet as the feature extraction backbone,
with a custom classification head for 5-class KL grading (0-4).

This is the expected best performer for KOA detection based on the
literature, owing to DenseNet's dense connectivity pattern which
promotes feature reuse and produces rich, multi-scale representations.

Architecture:
    Input (224,224,3) → DenseNet169 (frozen) → GlobalAveragePooling2D →
    Dense(512, relu) → BatchNormalization → Dropout(0.5) →
    Dense(256, relu) → BatchNormalization → Dropout(0.3) →
    Dense(5, softmax)

Total params: ~14.3M (backbone) + classifier head
Reference: Huang et al., "Densely Connected Convolutional Networks", 2017.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet169


def get_model_name():
    """Return the string identifier for this model.

    Returns:
        str: Model name used for logging, saving, and factory lookup.
    """
    return "densenet169"


def build_model(input_shape=(224, 224, 3), num_classes=5,
                freeze_backbone=True):
    """Build and compile DenseNet169-based classification model.

    Constructs a DenseNet169 backbone with ImageNet weights followed by
    a custom classification head for KL grade prediction. DenseNet's
    dense connectivity ensures maximum information flow, making it
    particularly effective for fine-grained medical image analysis.

    Args:
        input_shape (tuple): Input image dimensions. Default (224, 224, 3).
        num_classes (int): Number of output classes. Default 5 (KL 0-4).
        freeze_backbone (bool): If True, freeze all backbone layers to
            train only the classification head. Default True.

    Returns:
        tf.keras.Model: Compiled Keras model ready for training.
    """
    # Load DenseNet169 backbone without the top classification layers
    backbone = DenseNet169(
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
                  name="densenet169_kl_classifier")

    # Compile with Adam optimizer and categorical crossentropy
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
    return model


def unfreeze_model(model, num_layers_to_unfreeze=40):
    """Unfreeze the last dense block of DenseNet169 for fine-tuning.

    By default, unfreezes the last 40 layers, which corresponds
    approximately to the final dense block (Dense Block 4). This
    block captures the highest-level features and benefits most
    from domain-specific fine-tuning.

    Args:
        model (tf.keras.Model): A compiled DenseNet169-based model
            returned by build_model().
        num_layers_to_unfreeze (int): Number of layers to unfreeze
            from the end of the backbone. Default 40 (approx. last
            dense block).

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

    print(f"\n[DenseNet169] Fine-tuning enabled.")
    print(f"Trainable layers: "
          f"{sum(1 for l in model.layers if l.trainable)}")
    print(f"Non-trainable layers: "
          f"{sum(1 for l in model.layers if not l.trainable)}")

    return model
