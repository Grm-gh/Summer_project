"""
train.py – Training pipeline for Knee OA Detection models.

Implements a two-phase transfer learning strategy:
    Phase 1 (Feature Extraction): Frozen backbone, train custom head (LR: 1e-4)
    Phase 2 (Fine-Tuning): Unfreeze last conv block, train end-to-end (LR: 1e-5)

Supports training all four model architectures (VGG16, ResNet50, DenseNet169,
EfficientNet-B0) sequentially with automatic callback management.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)

from src.dataset import create_data_generators, get_class_weights
from src.models import get_model


def get_callbacks(model_name, save_dir="results/models"):
    """Create a list of training callbacks.

    Args:
        model_name (str): Name of the model (used in checkpoint filename).
        save_dir (str or Path): Directory to save model checkpoints.

    Returns:
        list: List of Keras callbacks:
            - EarlyStopping (patience=10, restore best weights)
            - ReduceLROnPlateau (patience=5, factor=0.5)
            - ModelCheckpoint (save best only by val_accuracy)
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=str(save_dir / f"{model_name}_best.keras"),
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
            verbose=1
        ),
    ]

    return callbacks


def train_model(model, train_gen, val_gen, epochs=50, class_weights=None,
                model_name="model", save_dir="results/models",
                fine_tune_epochs=None, fine_tune_lr=1e-5,
                unfreeze_fn=None):
    """Train a model using the two-phase transfer learning strategy.

    Phase 1 – Feature Extraction:
        Train with frozen backbone for min(15, epochs) epochs.
    Phase 2 – Fine-Tuning:
        Unfreeze backbone, reduce LR, train remaining epochs.

    Args:
        model (tf.keras.Model): Compiled model to train.
        train_gen: Training data generator.
        val_gen: Validation data generator.
        epochs (int): Total number of epochs. Default 50.
        class_weights (dict, optional): Class weight mapping for imbalance.
        model_name (str): Model identifier for logging/saving. Default "model".
        save_dir (str or Path): Directory for checkpoints. Default "results/models".
        fine_tune_epochs (int, optional): Epochs for phase 1. Default min(15, epochs).
        fine_tune_lr (float): Learning rate for fine-tuning phase. Default 1e-5.
        unfreeze_fn (callable, optional): Function to unfreeze model layers.
            Should accept model and return modified model.

    Returns:
        dict: Combined training history with keys 'accuracy', 'val_accuracy',
            'loss', 'val_loss' from both phases.
    """
    if fine_tune_epochs is None:
        fine_tune_epochs = min(15, epochs)

    remaining_epochs = epochs - fine_tune_epochs

    print(f"\n{'='*60}")
    print(f"  Training: {model_name}")
    print(f"  Phase 1: {fine_tune_epochs} epochs (feature extraction)")
    print(f"  Phase 2: {remaining_epochs} epochs (fine-tuning)")
    print(f"{'='*60}\n")

    # ── Phase 1: Feature Extraction ──────────────────────────────────
    print(f"[Phase 1] Feature Extraction – Backbone Frozen")
    print(f"{'─'*60}")

    callbacks_p1 = get_callbacks(f"{model_name}_phase1", save_dir)

    history_p1 = model.fit(
        train_gen,
        epochs=fine_tune_epochs,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks_p1,
        verbose=1
    )

    # ── Phase 2: Fine-Tuning ─────────────────────────────────────────
    if remaining_epochs > 0 and unfreeze_fn is not None:
        print(f"\n[Phase 2] Fine-Tuning – Backbone Partially Unfrozen")
        print(f"{'─'*60}")

        model = unfreeze_fn(model)

        callbacks_p2 = get_callbacks(f"{model_name}_phase2", save_dir)

        history_p2 = model.fit(
            train_gen,
            epochs=remaining_epochs,
            validation_data=val_gen,
            class_weight=class_weights,
            callbacks=callbacks_p2,
            verbose=1
        )
    else:
        history_p2 = None

    # ── Combine histories ────────────────────────────────────────────
    combined_history = _combine_histories(history_p1, history_p2)

    # Save final model
    final_path = Path(save_dir) / f"{model_name}_final.keras"
    model.save(str(final_path))
    print(f"\nFinal model saved: {final_path}")

    # Save history
    history_path = Path(save_dir) / f"{model_name}_history.json"
    _save_history(combined_history, history_path)

    return combined_history


def _combine_histories(h1, h2):
    """Combine training histories from two phases.

    Args:
        h1: History from phase 1.
        h2: History from phase 2 (can be None).

    Returns:
        dict: Combined history dictionary.
    """
    combined = {}
    for key in h1.history:
        combined[key] = h1.history[key].copy()
        if h2 is not None and key in h2.history:
            combined[key].extend(h2.history[key])

    return combined


def _save_history(history, filepath):
    """Save training history to JSON.

    Args:
        history (dict): Training history dictionary.
        filepath (str or Path): Output file path.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy types for JSON serialization
    serializable = {}
    for key, values in history.items():
        serializable[key] = [float(v) for v in values]

    with open(filepath, "w") as f:
        json.dump(serializable, f, indent=2)

    print(f"Training history saved: {filepath}")


def train_all_models(data_dir, results_dir="results", img_size=224,
                     batch_size=32, epochs=50):
    """Train all four model architectures and compare results.

    Sequentially trains VGG16, ResNet50, DenseNet169, and EfficientNet-B0
    on the same data, saving all models and training histories.

    Args:
        data_dir (str or Path): Root data directory with grade subfolders.
        results_dir (str or Path): Root results directory. Default "results".
        img_size (int): Image dimension. Default 224.
        batch_size (int): Batch size. Default 32.
        epochs (int): Total epochs per model. Default 50.

    Returns:
        dict: Mapping of model_name to training history dict.
    """
    results_dir = Path(results_dir)
    model_dir = results_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # Create data generators (shared across all models)
    print("Creating data generators...")
    train_gen, val_gen = create_data_generators(
        data_dir, img_size=img_size, batch_size=batch_size
    )

    # Compute class weights
    class_weights = get_class_weights(train_gen.classes)

    model_names = ["vgg16", "resnet50", "densenet169", "efficientnet"]
    all_histories = {}

    for name in model_names:
        print(f"\n{'#'*60}")
        print(f"#  MODEL: {name.upper()}")
        print(f"{'#'*60}")

        try:
            # Get model builder module
            module = get_model(name)

            # Build model with frozen backbone
            model = module.build_model(
                input_shape=(img_size, img_size, 3),
                num_classes=5,
                freeze_backbone=True
            )

            # Train with two-phase strategy
            history = train_model(
                model=model,
                train_gen=train_gen,
                val_gen=val_gen,
                epochs=epochs,
                class_weights=class_weights,
                model_name=name,
                save_dir=str(model_dir),
                unfreeze_fn=module.unfreeze_model
            )

            all_histories[name] = history

            # Plot training curves for this model
            plot_training_history(history, name,
                                 save_dir=str(results_dir / "plots"))

            # Clear session to free GPU memory between models
            tf.keras.backend.clear_session()

        except Exception as e:
            print(f"\n[ERROR] Failed to train {name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'='*60}")
    print(f"  All models trained! Results saved to: {results_dir}")
    print(f"{'='*60}")

    return all_histories


def plot_training_history(history, model_name, save_dir="results/plots"):
    """Plot training and validation accuracy/loss curves.

    Creates a side-by-side figure with accuracy (left) and loss (right)
    curves for both training and validation sets.

    Args:
        history (dict): Training history dictionary.
        model_name (str): Model name for the title.
        save_dir (str or Path): Directory to save the plot.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs_range = range(1, len(history["accuracy"]) + 1)

    # Accuracy plot
    ax1.plot(epochs_range, history["accuracy"], "b-o",
             label="Train Accuracy", markersize=3, linewidth=1.5)
    ax1.plot(epochs_range, history["val_accuracy"], "r-o",
             label="Val Accuracy", markersize=3, linewidth=1.5)
    ax1.set_title(f"{model_name.upper()} – Accuracy",
                  fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])

    # Loss plot
    ax2.plot(epochs_range, history["loss"], "b-o",
             label="Train Loss", markersize=3, linewidth=1.5)
    ax2.plot(epochs_range, history["val_loss"], "r-o",
             label="Val Loss", markersize=3, linewidth=1.5)
    ax2.set_title(f"{model_name.upper()} – Loss",
                  fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Loss", fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    save_path = save_dir / f"{model_name}_training_history.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    print(f"Training history plot saved: {save_path}")
    plt.close()
