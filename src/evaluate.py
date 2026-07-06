"""
evaluate.py – Model evaluation and comparison for Knee OA Detection.

Provides comprehensive evaluation metrics including accuracy, precision,
recall, F1-score, confusion matrices, ROC curves, and multi-model
comparison tables and plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, f1_score, precision_score, recall_score
)
from sklearn.preprocessing import label_binarize


# Default class names for KL grading
CLASS_NAMES = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]


def evaluate_model(model, test_gen, class_names=None):
    """Evaluate a trained model on the test set.

    Args:
        model (tf.keras.Model): Trained Keras model.
        test_gen: Test data generator (DirectoryIterator).
        class_names (list, optional): Class label names.

    Returns:
        dict: Evaluation results containing:
            - accuracy (float)
            - classification_report (str)
            - confusion_matrix (np.ndarray)
            - y_true (np.ndarray): True labels
            - y_pred (np.ndarray): Predicted labels
            - y_pred_proba (np.ndarray): Prediction probabilities
    """
    if class_names is None:
        class_names = CLASS_NAMES

    # Get predictions
    print("Generating predictions on test set...")
    y_pred_proba = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = test_gen.classes

    # Compute metrics
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   digits=4)
    cm = confusion_matrix(y_true, y_pred)

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")

    print(f"\n{'='*50}")
    print(f"  Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Macro F1:      {macro_f1:.4f}")
    print(f"  Weighted F1:   {weighted_f1:.4f}")
    print(f"{'='*50}")
    print(f"\nClassification Report:")
    print(report)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_pred_proba": y_pred_proba,
    }


def plot_confusion_matrix(cm, class_names=None, model_name="Model",
                          save_dir="results/plots"):
    """Plot a confusion matrix as a heatmap.

    Shows both raw counts and percentages for each cell.

    Args:
        cm (np.ndarray): Confusion matrix from sklearn.
        class_names (list, optional): Class label names.
        model_name (str): Model name for the title.
        save_dir (str or Path): Directory to save the plot.
    """
    if class_names is None:
        class_names = CLASS_NAMES

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Compute percentages
    cm_percent = cm.astype("float") / cm.sum(axis=1, keepdims=True) * 100

    # Create annotation labels with count and percentage
    annotations = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annotations[i, j] = f"{cm[i,j]}\n({cm_percent[i,j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(cm, annot=annotations, fmt="", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, linewidths=0.5, linecolor="gray",
                cbar_kws={"label": "Count"})

    ax.set_xlabel("Predicted Label", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=13, fontweight="bold")
    ax.set_title(f"Confusion Matrix – {model_name.upper()}",
                 fontsize=15, fontweight="bold")

    plt.tight_layout()

    save_path = save_dir / f"{model_name}_confusion_matrix.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    print(f"Confusion matrix saved: {save_path}")
    plt.close()


def plot_roc_curves(y_true, y_pred_proba, class_names=None,
                    model_name="Model", save_dir="results/plots"):
    """Plot one-vs-rest ROC curves with AUC for each class.

    Args:
        y_true (np.ndarray): True labels (integer).
        y_pred_proba (np.ndarray): Prediction probabilities (N, num_classes).
        class_names (list, optional): Class label names.
        model_name (str): Model name for the title.
        save_dir (str or Path): Directory to save the plot.
    """
    if class_names is None:
        class_names = CLASS_NAMES

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    n_classes = len(class_names)

    # Binarize true labels for one-vs-rest
    y_true_bin = label_binarize(y_true, classes=range(n_classes))

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.viridis(np.linspace(0, 0.9, n_classes))

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i], linewidth=2,
                label=f"{class_names[i]} (AUC = {roc_auc:.3f})")

    # Diagonal reference line
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5,
            label="Random (AUC = 0.500)")

    ax.set_xlabel("False Positive Rate", fontsize=13, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=13, fontweight="bold")
    ax.set_title(f"ROC Curves (One-vs-Rest) – {model_name.upper()}",
                 fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()

    save_path = save_dir / f"{model_name}_roc_curves.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    print(f"ROC curves saved: {save_path}")
    plt.close()


def compare_models(results_dict, save_dir="results"):
    """Create a comparison table and bar chart across all models.

    Args:
        results_dict (dict): Mapping of model_name to evaluation results
            (as returned by evaluate_model).
        save_dir (str or Path): Directory to save outputs.

    Returns:
        pd.DataFrame: Comparison table with metrics for each model.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, results in results_dict.items():
        y_true = results["y_true"]
        y_pred = results["y_pred"]

        per_class_f1 = f1_score(y_true, y_pred, average=None)
        per_class_precision = precision_score(y_true, y_pred, average=None)
        per_class_recall = recall_score(y_true, y_pred, average=None)

        row = {
            "Model": name.upper(),
            "Accuracy": results["accuracy"],
            "Macro F1": results["macro_f1"],
            "Weighted F1": results["weighted_f1"],
        }

        # Add per-class F1 scores
        for i, cls_name in enumerate(CLASS_NAMES):
            if i < len(per_class_f1):
                row[f"F1 {cls_name}"] = per_class_f1[i]

        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values("Accuracy", ascending=False).reset_index(drop=True)

    # Save as CSV
    csv_path = save_dir / "comparison.csv"
    df.to_csv(str(csv_path), index=False)
    print(f"\nComparison table saved: {csv_path}")
    print(f"\n{df.to_string(index=False)}")

    # Plot comparison bar chart
    _plot_comparison_chart(df, save_dir)

    return df


def _plot_comparison_chart(df, save_dir):
    """Plot a grouped bar chart comparing model performance.

    Args:
        df (pd.DataFrame): Comparison dataframe.
        save_dir (str or Path): Directory to save the plot.
    """
    save_dir = Path(save_dir)
    plots_dir = save_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    models = df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.25

    metrics = ["Accuracy", "Macro F1", "Weighted F1"]
    colors = ["#2196F3", "#4CAF50", "#FF9800"]

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        values = df[metric].tolist()
        bars = ax.bar(x + i * width, values, width, label=metric,
                      color=color, edgecolor="black", linewidth=0.5)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9,
                    fontweight="bold")

    ax.set_xlabel("Model", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score", fontsize=13, fontweight="bold")
    ax.set_title("Model Performance Comparison",
                 fontsize=15, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(models, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim([0, 1.1])
    ax.grid(True, axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    save_path = plots_dir / "model_comparison.png"
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    print(f"Comparison chart saved: {save_path}")
    plt.close()


def generate_full_report(results_dict, save_dir="results"):
    """Generate all evaluation visualizations and comparison.

    Produces confusion matrices, ROC curves, and comparison table/chart
    for all models in results_dict.

    Args:
        results_dict (dict): Mapping of model_name to evaluation results.
        save_dir (str or Path): Root results directory.

    Returns:
        pd.DataFrame: Final comparison table.
    """
    save_dir = Path(save_dir)
    plots_dir = save_dir / "plots"

    print(f"\n{'='*60}")
    print(f"  Generating Full Evaluation Report")
    print(f"{'='*60}\n")

    for name, results in results_dict.items():
        print(f"\n── {name.upper()} ──")

        # Confusion matrix
        plot_confusion_matrix(
            results["confusion_matrix"],
            model_name=name,
            save_dir=str(plots_dir)
        )

        # ROC curves
        plot_roc_curves(
            results["y_true"],
            results["y_pred_proba"],
            model_name=name,
            save_dir=str(plots_dir)
        )

    # Comparison table and chart
    comparison_df = compare_models(results_dict, save_dir=str(save_dir))

    print(f"\n{'='*60}")
    print(f"  Report complete! All outputs saved to: {save_dir}")
    print(f"{'='*60}")

    return comparison_df
