"""
main.py – Knee Osteoarthritis Detection: Complete Training & Evaluation Pipeline

This script is designed to run on Kaggle Notebooks (P100 GPU).
It trains all 4 CNN architectures, evaluates them, generates Grad-CAM
visualizations, and produces a final comparison report.

Usage on Kaggle:
    1. Upload this project as a Kaggle dataset or use the notebook interface
    2. Add the "Knee Osteoarthritis Dataset with Severity Grading" dataset
    3. Enable GPU accelerator
    4. Run this script or copy cells into a notebook

Usage locally:
    python main.py --data_dir data/train --test_dir data/test
"""

import os
import sys
import argparse
import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from datetime import datetime

# ──────────────────────────────────────────────────────────────────────
# Setup paths (auto-detect Kaggle vs local)
# ──────────────────────────────────────────────────────────────────────

def setup_environment():
    """Detect environment and configure paths."""
    is_kaggle = os.path.exists("/kaggle/working")

    if is_kaggle:
        # Kaggle Notebook paths
        # Adjust the dataset slug to match your Kaggle dataset name
        data_root = Path("/kaggle/input")

        # Find the dataset directory (may vary by slug)
        dataset_dirs = [d for d in data_root.iterdir() if d.is_dir()]
        if dataset_dirs:
            data_root = dataset_dirs[0]
            print(f"Found Kaggle dataset: {data_root}")

        # Check for train/test subdirectories
        if (data_root / "train").exists():
            train_dir = data_root / "train"
            test_dir = data_root / "test" if (data_root / "test").exists() \
                else data_root / "val"
        else:
            train_dir = data_root
            test_dir = data_root

        results_dir = Path("/kaggle/working/results")

        # Add project src to path if uploaded as dataset
        for d in Path("/kaggle/input").iterdir():
            src_path = d / "src"
            if src_path.exists():
                sys.path.insert(0, str(d))
                break
    else:
        # Local development paths
        project_root = Path(__file__).resolve().parent
        train_dir = project_root / "data" / "train"
        test_dir = project_root / "data" / "test"
        results_dir = project_root / "results"

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "models").mkdir(parents=True, exist_ok=True)
    (results_dir / "plots").mkdir(parents=True, exist_ok=True)

    config = {
        "train_dir": train_dir,
        "test_dir": test_dir,
        "results_dir": results_dir,
        "model_dir": results_dir / "models",
        "plots_dir": results_dir / "plots",
        "is_kaggle": is_kaggle,
    }

    print(f"\n{'='*60}")
    print(f"  Environment: {'Kaggle' if is_kaggle else 'Local'}")
    print(f"  Train dir:   {train_dir}")
    print(f"  Test dir:    {test_dir}")
    print(f"  Results dir: {results_dir}")
    print(f"  GPU:         {tf.config.list_physical_devices('GPU')}")
    print(f"  TensorFlow:  {tf.__version__}")
    print(f"{'='*60}\n")

    return config


# ──────────────────────────────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────────────────────────────

def main(train_dir=None, test_dir=None, results_dir=None,
         models_to_train=None, epochs=50, batch_size=32, img_size=224):
    """Run the complete training and evaluation pipeline.

    Args:
        train_dir (str, optional): Override training data directory.
        test_dir (str, optional): Override test data directory.
        results_dir (str, optional): Override results directory.
        models_to_train (list, optional): List of model names to train.
            Default: ['vgg16', 'resnet50', 'densenet169', 'efficientnet'].
        epochs (int): Total training epochs. Default 50.
        batch_size (int): Batch size. Default 32.
        img_size (int): Image dimension. Default 224.
    """
    # Setup
    config = setup_environment()
    if train_dir:
        config["train_dir"] = Path(train_dir)
    if test_dir:
        config["test_dir"] = Path(test_dir)
    if results_dir:
        config["results_dir"] = Path(results_dir)

    if models_to_train is None:
        models_to_train = ["vgg16", "resnet50", "densenet169", "efficientnet"]

    from src.dataset import (create_data_generators, create_test_generator,
                             get_class_weights, plot_class_distribution,
                             plot_sample_images)
    from src.models import get_model
    from src.train import train_model, plot_training_history
    from src.evaluate import (evaluate_model, generate_full_report)
    from src.gradcam import visualize_gradcam

    # ── Step 1: Explore the dataset ─────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 1: Dataset Exploration")
    print("="*60)

    plot_class_distribution(
        config["train_dir"],
        save_path=str(config["plots_dir"] / "class_distribution.png")
    )

    plot_sample_images(
        config["train_dir"], n_per_class=3,
        save_path=str(config["plots_dir"] / "sample_images.png")
    )

    # ── Step 2: Create data generators ──────────────────────────────
    print("\n" + "="*60)
    print("  STEP 2: Data Generators")
    print("="*60)

    train_gen, val_gen = create_data_generators(
        config["train_dir"],
        img_size=img_size,
        batch_size=batch_size
    )

    # Create test generator if test directory exists and is different
    if config["test_dir"].exists() and config["test_dir"] != config["train_dir"]:
        test_gen = create_test_generator(
            config["test_dir"],
            img_size=img_size,
            batch_size=batch_size
        )
    else:
        test_gen = val_gen
        print("Using validation set as test set.")

    class_weights = get_class_weights(train_gen.classes)

    # ── Step 3: Train all models ────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 3: Model Training")
    print("="*60)

    all_histories = {}
    all_results = {}

    for model_name in models_to_train:
        print(f"\n{'#'*60}")
        print(f"#  TRAINING: {model_name.upper()}")
        print(f"{'#'*60}")

        try:
            # Build model
            module = get_model(model_name)
            model = module.build_model(
                input_shape=(img_size, img_size, 3),
                num_classes=5,
                freeze_backbone=True
            )

            # Train
            history = train_model(
                model=model,
                train_gen=train_gen,
                val_gen=val_gen,
                epochs=epochs,
                class_weights=class_weights,
                model_name=model_name,
                save_dir=str(config["model_dir"]),
                unfreeze_fn=module.unfreeze_model
            )

            all_histories[model_name] = history

            # Plot training curves
            plot_training_history(
                history, model_name,
                save_dir=str(config["plots_dir"])
            )

            # ── Step 4: Evaluate ────────────────────────────────────
            print(f"\nEvaluating {model_name.upper()}...")
            results = evaluate_model(model, test_gen)
            all_results[model_name] = results

            # Grad-CAM for a few sample images
            print(f"\nGenerating Grad-CAM for {model_name.upper()}...")
            try:
                # Get a few test images for Grad-CAM
                test_dir_path = config["test_dir"] if config["test_dir"].exists() \
                    else config["train_dir"]
                sample_images = []
                for grade_dir in sorted(test_dir_path.iterdir()):
                    if grade_dir.is_dir():
                        imgs = list(grade_dir.glob("*.png")) + \
                               list(grade_dir.glob("*.jpg"))
                        if imgs:
                            sample_images.append(str(imgs[0]))

                if sample_images:
                    for i, img_path in enumerate(sample_images[:5]):
                        visualize_gradcam(
                            model, img_path,
                            save_path=str(config["plots_dir"] /
                                          f"{model_name}_gradcam_grade{i}.png")
                        )
            except Exception as e:
                print(f"  Grad-CAM failed for {model_name}: {e}")

            # Clear GPU memory
            tf.keras.backend.clear_session()

        except Exception as e:
            print(f"\n[ERROR] {model_name}: {e}")
            import traceback
            traceback.print_exc()
            tf.keras.backend.clear_session()
            continue

    # ── Step 5: Generate comparison report ──────────────────────────
    if all_results:
        print("\n" + "="*60)
        print("  STEP 5: Model Comparison Report")
        print("="*60)

        comparison_df = generate_full_report(
            all_results,
            save_dir=str(config["results_dir"])
        )

        print("\n\nFinal Comparison:")
        print(comparison_df.to_string(index=False))

    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE!")
    print(f"  Results saved to: {config['results_dir']}")
    print(f"{'='*60}")

    return all_histories, all_results


# ──────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Knee OA Detection – Train & Evaluate CNN Models"
    )
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Training data directory")
    parser.add_argument("--test_dir", type=str, default=None,
                        help="Test data directory")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="Results output directory")
    parser.add_argument("--models", nargs="+",
                        default=["vgg16", "resnet50", "densenet169",
                                 "efficientnet"],
                        help="Models to train")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size")
    parser.add_argument("--img_size", type=int, default=224,
                        help="Image dimension (square)")

    args = parser.parse_args()

    main(
        train_dir=args.data_dir,
        test_dir=args.test_dir,
        results_dir=args.results_dir,
        models_to_train=args.models,
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size
    )
