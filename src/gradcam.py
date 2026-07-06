"""
gradcam.py – Gradient-weighted Class Activation Mapping (Grad-CAM).

Generates visual explanations for CNN predictions by highlighting the
image regions most relevant to the predicted class. This is critical
for research credibility — it shows the model focuses on anatomically
correct regions (joint space, osteophytes) rather than artifacts.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep
           Networks via Gradient-based Localization", 2017.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import tensorflow as tf
from pathlib import Path


# Default class names for KL grading
CLASS_NAMES = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]


def get_gradcam_heatmap(model, img_array, pred_class=None,
                        last_conv_layer_name=None):
    """Generate a Grad-CAM heatmap for a given image and class.

    Computes the gradient of the predicted (or specified) class score
    with respect to the feature maps of the last convolutional layer,
    producing a heatmap of the most important regions.

    Args:
        model (tf.keras.Model): Trained Keras model.
        img_array (np.ndarray): Preprocessed image with shape (1, H, W, 3).
        pred_class (int, optional): Target class index. If None, uses the
            model's top prediction.
        last_conv_layer_name (str, optional): Name of the last conv layer.
            If None, auto-detects by searching for the last Conv2D layer.

    Returns:
        np.ndarray: Heatmap of shape (H', W') with values in [0, 1].
    """
    # Auto-detect last conv layer if not specified
    if last_conv_layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break
            # Also check inside nested models (backbone)
            if hasattr(layer, "layers"):
                for sub_layer in reversed(layer.layers):
                    if isinstance(sub_layer, tf.keras.layers.Conv2D):
                        last_conv_layer_name = sub_layer.name
                        break
                if last_conv_layer_name:
                    break

    if last_conv_layer_name is None:
        raise ValueError("Could not find a Conv2D layer in the model.")

    # Find the layer (handle nested models)
    try:
        last_conv_layer = model.get_layer(last_conv_layer_name)
    except ValueError:
        # Search in nested models
        for layer in model.layers:
            if hasattr(layer, "get_layer"):
                try:
                    last_conv_layer = layer.get_layer(last_conv_layer_name)
                    break
                except ValueError:
                    continue

    # Build a model that outputs both conv layer activations and predictions
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[last_conv_layer.output, model.output]
    )

    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_class is None:
            pred_class = tf.argmax(predictions[0])
        class_output = predictions[:, pred_class]

    # Gradient of the class w.r.t. conv layer output
    grads = tape.gradient(class_output, conv_outputs)

    # Global average pooling of gradients → channel importance weights
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight the conv output channels by their importance
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ReLU and normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def overlay_gradcam(original_image, heatmap, alpha=0.4):
    """Overlay a Grad-CAM heatmap on the original image.

    Args:
        original_image (np.ndarray): Original image (H, W, 3) in [0, 1].
        heatmap (np.ndarray): Grad-CAM heatmap (H', W') in [0, 1].
        alpha (float): Blending factor for the overlay. Default 0.4.

    Returns:
        np.ndarray: Overlaid image (H, W, 3) in [0, 1].
    """
    import cv2

    # Resize heatmap to match original image
    heatmap_resized = cv2.resize(heatmap,
                                 (original_image.shape[1],
                                  original_image.shape[0]))

    # Apply colormap (jet)
    heatmap_colored = cm.jet(heatmap_resized)[:, :, :3]  # Drop alpha

    # Ensure original is float [0, 1]
    if original_image.max() > 1.0:
        original_image = original_image / 255.0

    # Blend
    overlaid = (1 - alpha) * original_image + alpha * heatmap_colored
    overlaid = np.clip(overlaid, 0, 1)

    return overlaid


def visualize_gradcam(model, image_path, class_names=None,
                      save_path=None, target_size=(224, 224)):
    """Full Grad-CAM visualization pipeline for a single image.

    Shows: Original | Heatmap | Overlay with predicted class label.

    Args:
        model (tf.keras.Model): Trained Keras model.
        image_path (str or Path): Path to the input image.
        class_names (list, optional): Class names for labels.
        save_path (str or Path, optional): If provided, saves the figure.
        target_size (tuple): Image target size. Default (224, 224).
    """
    import cv2

    if class_names is None:
        class_names = CLASS_NAMES

    # Load and preprocess image
    img = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, target_size)
    img_normalized = img_resized.astype(np.float32) / 255.0

    # Add batch dimension
    img_batch = np.expand_dims(img_normalized, axis=0)

    # Get prediction
    prediction = model.predict(img_batch, verbose=0)
    pred_class = np.argmax(prediction[0])
    confidence = prediction[0][pred_class]

    # Generate Grad-CAM heatmap
    heatmap = get_gradcam_heatmap(model, img_batch, pred_class)

    # Create overlay
    overlay = overlay_gradcam(img_normalized, heatmap)

    # Resize heatmap for display
    heatmap_display = cv2.resize(heatmap,
                                 (img_normalized.shape[1],
                                  img_normalized.shape[0]))

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].imshow(img_normalized)
    axes[0].set_title("Original Image", fontsize=13, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(heatmap_display, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap", fontsize=13, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay", fontsize=13, fontweight="bold")
    axes[2].axis("off")

    pred_label = class_names[pred_class] if pred_class < len(class_names) \
        else f"Class {pred_class}"

    plt.suptitle(
        f"Prediction: {pred_label} (Confidence: {confidence:.2%})",
        fontsize=15, fontweight="bold", y=1.02
    )
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"Grad-CAM visualization saved: {save_path}")

    plt.show()
    plt.close()


def visualize_gradcam_grid(model, image_paths, class_names=None,
                           save_path=None, target_size=(224, 224),
                           cols=4):
    """Create a grid of Grad-CAM overlays for multiple images.

    Args:
        model (tf.keras.Model): Trained Keras model.
        image_paths (list): List of image file paths.
        class_names (list, optional): Class names.
        save_path (str or Path, optional): If provided, saves the figure.
        target_size (tuple): Image target size. Default (224, 224).
        cols (int): Number of columns in the grid. Default 4.
    """
    import cv2

    if class_names is None:
        class_names = CLASS_NAMES

    n = len(image_paths)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))

    if rows == 1:
        axes = axes.reshape(1, -1) if cols > 1 else np.array([[axes]])

    for idx, img_path in enumerate(image_paths):
        row, col = idx // cols, idx % cols
        ax = axes[row, col]

        try:
            # Load and preprocess
            img = cv2.imread(str(img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, target_size)
            img_normalized = img_resized.astype(np.float32) / 255.0
            img_batch = np.expand_dims(img_normalized, axis=0)

            # Predict and generate heatmap
            prediction = model.predict(img_batch, verbose=0)
            pred_class = np.argmax(prediction[0])
            confidence = prediction[0][pred_class]
            heatmap = get_gradcam_heatmap(model, img_batch, pred_class)
            overlay = overlay_gradcam(img_normalized, heatmap)

            ax.imshow(overlay)

            pred_label = class_names[pred_class] \
                if pred_class < len(class_names) else f"Class {pred_class}"
            ax.set_title(f"{pred_label}\n({confidence:.1%})",
                         fontsize=10, fontweight="bold")
        except Exception as e:
            ax.text(0.5, 0.5, f"Error:\n{str(e)[:30]}",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=9)

        ax.axis("off")

    # Hide unused subplots
    for idx in range(n, rows * cols):
        row, col = idx // cols, idx % cols
        axes[row, col].axis("off")

    plt.suptitle("Grad-CAM Visualization Grid",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"Grad-CAM grid saved: {save_path}")

    plt.show()
    plt.close()
