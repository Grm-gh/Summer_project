# ============================================================================
# 🦴 Knee Osteoarthritis Detection Using Deep Learning
# ============================================================================
# KAGGLE-READY — Paste ALL of this into a single Kaggle notebook cell & run!
#
# Before running:
#   1. Click "+ Add Input" → search "Knee Osteoarthritis Dataset with Severity"
#      → add dataset by "shashwatwork"
#   2. Settings → Accelerator → GPU P100 (or T4 x2)
# ============================================================================

# ── Imports ──────────────────────────────────────────────────────────────────
import os, sys, json, gc, glob, warnings
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for Kaggle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, f1_score
)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf  # type: ignore
from tensorflow.keras import layers, Model  # type: ignore
from tensorflow.keras.applications import VGG16, ResNet50, DenseNet169, EfficientNetB0  # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint  # type: ignore

warnings.filterwarnings("ignore")
print(f"TensorFlow: {tf.__version__}")
print(f"GPU: {tf.config.list_physical_devices('GPU')}")

# ============================================================================
# CONFIGURATION
# ============================================================================
IMG_SIZE      = 224
BATCH_SIZE    = 16        # 16 is safer for Kaggle GPU memory
EPOCHS        = 30        # Reduced to avoid Kaggle 9-hour timeout
PHASE1_EPOCHS = 10        # Phase 1: feature extraction
INITIAL_LR    = 1e-4
FINE_TUNE_LR  = 1e-5
SEED          = 42
NUM_CLASSES   = 5
CLASS_NAMES   = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]

# ── Output directories ──
RESULTS_DIR = Path("/kaggle/working/results")
MODELS_DIR  = RESULTS_DIR / "models"
PLOTS_DIR   = RESULTS_DIR / "plots"
for d in [RESULTS_DIR, MODELS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATASET PATH AUTO-DETECTION (handles all known Kaggle layouts)
# ============================================================================
print("\n🔍 Searching for dataset...")

TRAIN_DIR = None
TEST_DIR  = None

# Scan everything under /kaggle/input
for root, dirs, files in os.walk("/kaggle/input"):
    # Look for a directory that contains grade sub-folders (0, 1, 2, 3, 4)
    grade_folders = [d for d in dirs if d in ("0", "1", "2", "3", "4")]
    if len(grade_folders) >= 3:  # at least 3 grade folders = likely a split
        root_p = Path(root)
        parent_name = root_p.name.lower()
        if parent_name in ("train", "training"):
            TRAIN_DIR = root_p
        elif parent_name in ("test", "testing", "val", "validation"):
            TEST_DIR = root_p
        elif TRAIN_DIR is None:
            # Might be a flat dataset with grade folders directly
            TRAIN_DIR = root_p

# If we found train but not test, check siblings
if TRAIN_DIR and not TEST_DIR:
    parent = TRAIN_DIR.parent
    for candidate in ["test", "Test", "val", "Val", "validation"]:
        p = parent / candidate
        if p.exists() and p.is_dir():
            TEST_DIR = p
            break

if TRAIN_DIR is None:
    print("❌ Dataset not found! Contents of /kaggle/input:")
    for p in Path("/kaggle/input").rglob("*"):
        if p.is_dir():
            print(f"  📁 {p}")
    raise RuntimeError("Please add the knee OA dataset to your notebook.")

print(f"✅ Train dir: {TRAIN_DIR}")
print(f"✅ Test dir:  {TEST_DIR if TEST_DIR else 'None (will use val split)'}")

# Quick check: list grades found
for gd in sorted(TRAIN_DIR.iterdir()):
    if gd.is_dir():
        n = len(list(gd.iterdir()))
        print(f"   Grade {gd.name}: {n} images")


# ============================================================================
# DATASET EXPLORATION
# ============================================================================
def plot_class_distribution(data_dir):
    data_dir = Path(data_dir)
    stats = {}
    for gd in sorted(data_dir.iterdir()):
        if gd.is_dir():
            stats[gd.name] = len([f for f in gd.iterdir() if f.is_file()])
    total = sum(stats.values())
    print(f"\nTotal images: {total}")

    fig, ax = plt.subplots(figsize=(10, 6))
    grades = list(stats.keys())
    counts = list(stats.values())
    colors = sns.color_palette("viridis", len(grades))
    bars = ax.bar(grades, counts, color=colors, edgecolor="black")
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+20,
                str(c), ha="center", fontweight="bold", fontsize=11)
    descs = ["Normal", "Doubtful", "Mild", "Moderate", "Severe"]
    ax.set_xticks(range(len(grades)))
    ax.set_xticklabels([f"Grade {g}\n({d})" for g, d in zip(grades, descs[:len(grades)])])
    ax.set_xlabel("KL Grade", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Images", fontsize=13, fontweight="bold")
    ax.set_title("Dataset Class Distribution", fontsize=15, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/"class_distribution.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()
    return stats

def plot_sample_images(data_dir, n_per_class=3):
    data_dir = Path(data_dir)
    grade_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    n = len(grade_dirs)
    descs = {"0":"Normal","1":"Doubtful","2":"Mild","3":"Moderate","4":"Severe"}
    fig, axes = plt.subplots(n, n_per_class, figsize=(4*n_per_class, 4*n))
    if n == 1: axes = axes.reshape(1, -1)
    for row, gd in enumerate(grade_dirs):
        imgs = sorted([f for f in gd.iterdir() if f.is_file()])
        for col in range(n_per_class):
            ax = axes[row, col]
            if col < len(imgs):
                img = cv2.imread(str(imgs[col]))
                if img is not None:
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.axis("off")
            if col == 0:
                ax.set_title(f"Grade {gd.name} ({descs.get(gd.name,'')})",
                            fontsize=11, fontweight="bold")
    plt.suptitle("Sample Knee X-rays by KL Grade", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/"sample_images.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

print("\n📊 Dataset Exploration")
plot_class_distribution(TRAIN_DIR)
plot_sample_images(TRAIN_DIR)


# ============================================================================
# DATA GENERATORS
# ============================================================================
def create_generators():
    """Create train, val, and test generators."""
    train_datagen = ImageDataGenerator(
        rescale=1.0/255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode="nearest",
        validation_split=0.15
    )
    val_datagen = ImageDataGenerator(rescale=1.0/255, validation_split=0.15)

    train_gen = train_datagen.flow_from_directory(
        str(TRAIN_DIR), target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode="categorical",
        subset="training", seed=SEED, shuffle=True
    )
    val_gen = val_datagen.flow_from_directory(
        str(TRAIN_DIR), target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode="categorical",
        subset="validation", seed=SEED, shuffle=False
    )

    # Test generator
    if TEST_DIR and TEST_DIR.exists():
        test_datagen = ImageDataGenerator(rescale=1.0/255)
        test_gen = test_datagen.flow_from_directory(
            str(TEST_DIR), target_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False
        )
        print(f"\n✅ Train: {train_gen.samples} | Val: {val_gen.samples} | Test: {test_gen.samples}")
    else:
        test_gen = val_gen
        print(f"\n✅ Train: {train_gen.samples} | Val: {val_gen.samples} | Test: using val set")

    print(f"   Classes: {train_gen.class_indices}")
    return train_gen, val_gen, test_gen

train_gen, val_gen, test_gen = create_generators()

# Class weights
classes = np.unique(train_gen.classes)
weights = compute_class_weight("balanced", classes=classes, y=train_gen.classes)
class_weights = dict(zip(classes.astype(int), weights))
print(f"   Class weights: {{{', '.join(f'{k}:{v:.2f}' for k,v in class_weights.items())}}}")


# ============================================================================
# MODEL BUILDER
# ============================================================================
def build_model(backbone_fn, name, freeze=True):
    """Build transfer learning model."""
    backbone = backbone_fn(weights="imagenet", include_top=False,
                           input_shape=(IMG_SIZE, IMG_SIZE, 3))
    if freeze:
        backbone.trainable = False

    x = layers.GlobalAveragePooling2D(name="gap")(backbone.output)
    x = layers.Dense(512, activation="relu", name="fc1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Dropout(0.5, name="dropout1")(x)
    x = layers.Dense(256, activation="relu", name="fc2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Dropout(0.3, name="dropout2")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = Model(inputs=backbone.input, outputs=outputs, name=f"{name}_classifier")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=INITIAL_LR),
                  loss="categorical_crossentropy", metrics=["accuracy"])

    trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    total = model.count_params()
    print(f"  {name}: {total:,} total | {trainable:,} trainable")
    return model


def unfreeze_for_finetuning(model, unfreeze_from=None, num_layers=None):
    """Selectively unfreeze layers for fine-tuning."""
    # First make everything non-trainable
    for layer in model.layers:
        layer.trainable = False

    # Unfreeze by name prefix or by count from end
    if unfreeze_from:
        found = False
        for layer in model.layers:
            if layer.name.startswith(unfreeze_from):
                found = True
            if found and not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True
    elif num_layers:
        for layer in model.layers[-num_layers:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True

    # Always keep classification head trainable
    for layer in model.layers:
        if layer.name in ("fc1", "fc2", "predictions", "bn1", "bn2", "gap",
                          "dropout1", "dropout2"):
            layer.trainable = True

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
                  loss="categorical_crossentropy", metrics=["accuracy"])

    t = sum(1 for l in model.layers if l.trainable)
    print(f"  Fine-tuning enabled: {t} trainable layers")
    return model


# ============================================================================
# MODEL CONFIGS
# ============================================================================
MODEL_CONFIGS = {
    "vgg16":       {"fn": VGG16,        "unfreeze_from": "block5_conv1", "num_layers": None},
    "resnet50":    {"fn": ResNet50,     "unfreeze_from": "conv5_block1", "num_layers": None},
    "densenet169": {"fn": DenseNet169,  "unfreeze_from": None,           "num_layers": 40},
    "efficientnet":{"fn": EfficientNetB0,"unfreeze_from": None,          "num_layers": 20},
}


# ============================================================================
# TRAINING
# ============================================================================
def train_single_model(name, cfg):
    """Train one model with two-phase strategy. Returns (model, history)."""
    print(f"\n{'='*60}")
    print(f"  🏋️  TRAINING: {name.upper()}")
    print(f"{'='*60}")

    p1 = min(PHASE1_EPOCHS, EPOCHS)
    p2 = EPOCHS - p1

    model = build_model(cfg["fn"], name, freeze=True)

    cb = [
        EarlyStopping(monitor="val_loss", patience=7,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(str(MODELS_DIR/f"{name}_best.keras"),
                       save_best_only=True, monitor="val_accuracy", verbose=1),
    ]

    # Phase 1
    print(f"\n── Phase 1: Feature Extraction ({p1} epochs) ──")
    h1 = model.fit(train_gen, epochs=p1, validation_data=val_gen,
                   class_weight=class_weights, callbacks=cb, verbose=1)

    # Phase 2
    history = dict(h1.history)
    if p2 > 0:
        print(f"\n── Phase 2: Fine-Tuning ({p2} epochs) ──")
        model = unfreeze_for_finetuning(
            model,
            unfreeze_from=cfg.get("unfreeze_from"),
            num_layers=cfg.get("num_layers")
        )
        cb2 = [
            EarlyStopping(monitor="val_loss", patience=7,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                              patience=3, min_lr=1e-7, verbose=1),
            ModelCheckpoint(str(MODELS_DIR/f"{name}_ft.keras"),
                           save_best_only=True, monitor="val_accuracy", verbose=1),
        ]
        h2 = model.fit(train_gen, epochs=p2, validation_data=val_gen,
                       class_weight=class_weights, callbacks=cb2, verbose=1)

        for k in h2.history:
            if k in history:
                history[k] = history[k] + h2.history[k]
            else:
                history[k] = h2.history[k]

    # Save
    model.save(str(MODELS_DIR/f"{name}_final.keras"))
    with open(str(MODELS_DIR/f"{name}_history.json"), "w") as f:
        json.dump({k: [float(v) for v in vs] for k, vs in history.items()}, f)

    print(f"✅ {name.upper()} done!")
    return model, history


def plot_history(history, name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ep = range(1, len(history["accuracy"])+1)
    ax1.plot(ep, history["accuracy"], "b-o", label="Train", ms=2)
    ax1.plot(ep, history["val_accuracy"], "r-o", label="Val", ms=2)
    ax1.set_title(f"{name.upper()} – Accuracy", fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.legend(); ax1.grid(alpha=0.3); ax1.set_ylim([0,1])

    ax2.plot(ep, history["loss"], "b-o", label="Train", ms=2)
    ax2.plot(ep, history["val_loss"], "r-o", label="Val", ms=2)
    ax2.set_title(f"{name.upper()} – Loss", fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/f"{name}_history.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()


# ============================================================================
# EVALUATION
# ============================================================================
def evaluate_single(model, test_gen, name):
    print(f"\n📊 Evaluating {name.upper()}...")
    test_gen.reset()
    y_proba = model.predict(test_gen, verbose=1)
    y_pred  = np.argmax(y_proba, axis=1)
    y_true  = test_gen.classes[:len(y_pred)]  # match lengths

    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")
    wf1 = f1_score(y_true, y_pred, average="weighted")
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n  {name.upper()} → Accuracy: {acc:.4f} | Macro-F1: {mf1:.4f} | Weighted-F1: {wf1:.4f}")
    print(report)

    # ── Confusion Matrix ──
    cm_pct = cm.astype("float") / cm.sum(axis=1, keepdims=True) * 100
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i,j] = f"{cm[i,j]}\n({cm_pct[i,j]:.1f}%)"
    fig, ax = plt.subplots(figsize=(10,8))
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted", fontsize=13, fontweight="bold")
    ax.set_ylabel("True", fontsize=13, fontweight="bold")
    ax.set_title(f"Confusion Matrix – {name.upper()}", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/f"{name}_cm.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    # ── ROC Curves ──
    y_true_bin = label_binarize(y_true, classes=range(NUM_CLASSES))
    fig, ax = plt.subplots(figsize=(10,8))
    colors = plt.cm.viridis(np.linspace(0, 0.9, NUM_CLASSES))
    for i in range(NUM_CLASSES):
        fpr, tpr, _ = roc_curve(y_true_bin[:,i], y_proba[:len(y_true),i])
        ax.plot(fpr, tpr, color=colors[i], lw=2,
                label=f"{CLASS_NAMES[i]} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0,1],[0,1],"k--",alpha=0.5)
    ax.set_xlabel("FPR", fontweight="bold"); ax.set_ylabel("TPR", fontweight="bold")
    ax.set_title(f"ROC – {name.upper()}", fontsize=15, fontweight="bold")
    ax.legend(fontsize=10); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/f"{name}_roc.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    return {"accuracy":acc, "macro_f1":mf1, "weighted_f1":wf1,
            "y_true":y_true, "y_pred":y_pred, "y_pred_proba":y_proba,
            "cm":cm, "report":report}


# ============================================================================
# GRAD-CAM
# ============================================================================
def make_gradcam(model, img_array, pred_class):
    """Safe Grad-CAM that handles nested backbone models."""
    # Find last Conv2D — check inside nested functional model first
    last_conv_layer = None
    for layer in model.layers:
        if hasattr(layer, "layers"):  # nested backbone
            for sub in reversed(layer.layers):
                if "conv" in sub.name.lower() and len(sub.output_shape) == 4:
                    last_conv_layer = sub
                    break
        if last_conv_layer:
            break

    # Fallback: search top-level layers
    if last_conv_layer is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer = layer
                break

    if last_conv_layer is None:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

    try:
        grad_model = tf.keras.Model(
            inputs=model.input,
            outputs=[last_conv_layer.output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array, training=False)
            loss = preds[:, pred_class]
        grads = tape.gradient(loss, conv_out)
        if grads is None:
            return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

        pooled = tf.reduce_mean(grads, axis=(0,1,2))
        heatmap = conv_out[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception as e:
        print(f"  Grad-CAM error: {e}")
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)


def show_gradcam_samples(model, name, data_dir, n=5):
    """Show Grad-CAM for one sample image per grade."""
    data_dir = Path(data_dir)
    grade_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])[:n]

    fig, axes = plt.subplots(len(grade_dirs), 3, figsize=(12, 4*len(grade_dirs)))
    if len(grade_dirs) == 1:
        axes = axes.reshape(1, -1)

    for row, gd in enumerate(grade_dirs):
        imgs = [f for f in gd.iterdir() if f.is_file()]
        if not imgs:
            continue
        img_path = imgs[0]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        img_norm = img_resized.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img_norm, 0)

        pred = model.predict(img_batch, verbose=0)
        pred_cls = int(np.argmax(pred[0]))
        conf = pred[0][pred_cls]

        heatmap = make_gradcam(model, img_batch, pred_cls)
        hm_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
        hm_color = plt.cm.jet(hm_resized)[:,:,:3]
        overlay = np.clip(0.6*img_norm + 0.4*hm_color, 0, 1)

        axes[row,0].imshow(img_norm)
        axes[row,0].set_title(f"True: Grade {gd.name}", fontweight="bold")
        axes[row,0].axis("off")

        axes[row,1].imshow(hm_resized, cmap="jet")
        axes[row,1].set_title("Grad-CAM Heatmap")
        axes[row,1].axis("off")

        axes[row,2].imshow(overlay)
        axes[row,2].set_title(f"Pred: {CLASS_NAMES[pred_cls]} ({conf:.0%})")
        axes[row,2].axis("off")

    plt.suptitle(f"Grad-CAM – {name.upper()}", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/f"{name}_gradcam.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()


# ============================================================================
# 🚀 RUN FULL PIPELINE
# ============================================================================
all_results = {}
all_histories = {}

for model_name, cfg in MODEL_CONFIGS.items():
    try:
        # ── Train ──
        model, history = train_single_model(model_name, cfg)
        all_histories[model_name] = history
        plot_history(history, model_name)

        # ── Evaluate ──
        results = evaluate_single(model, test_gen, model_name)
        all_results[model_name] = results

        # ── Grad-CAM ──
        try:
            sample_dir = TEST_DIR if (TEST_DIR and TEST_DIR.exists()) else TRAIN_DIR
            show_gradcam_samples(model, model_name, sample_dir)
        except Exception as e:
            print(f"  Grad-CAM skipped: {e}")

        # ── Free GPU memory ──
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        print(f"🧹 GPU memory cleared after {model_name}")

    except Exception as e:
        print(f"\n❌ {model_name} FAILED: {e}")
        import traceback; traceback.print_exc()
        tf.keras.backend.clear_session()
        gc.collect()


# ============================================================================
# 📊 FINAL COMPARISON
# ============================================================================
if all_results:
    print(f"\n{'='*60}")
    print(f"  📊 FINAL MODEL COMPARISON")
    print(f"{'='*60}\n")

    rows = []
    for name, res in all_results.items():
        rows.append({
            "Model": name.upper(),
            "Accuracy": res["accuracy"],
            "Macro F1": res["macro_f1"],
            "Weighted F1": res["weighted_f1"],
        })

    df = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    print(df.to_string(index=False, float_format="%.4f"))
    df.to_csv(str(RESULTS_DIR/"comparison.csv"), index=False)

    # ── Comparison bar chart ──
    fig, ax = plt.subplots(figsize=(12, 6))
    models_list = df["Model"].tolist()
    x = np.arange(len(models_list))
    w = 0.25
    metrics = ["Accuracy", "Macro F1", "Weighted F1"]
    colors = ["#2196F3", "#4CAF50", "#FF9800"]

    for i, (m, c) in enumerate(zip(metrics, colors)):
        vals = df[m].tolist()
        bars = ax.bar(x+i*w, vals, w, label=m, color=c, edgecolor="black", lw=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(x+w); ax.set_xticklabels(models_list, fontsize=11)
    ax.set_ylabel("Score", fontsize=13, fontweight="bold")
    ax.set_title("Model Performance Comparison", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11); ax.set_ylim([0, 1.15])
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/"comparison.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    print(f"\n✅ Models saved to: {MODELS_DIR}")
    print(f"✅ Plots saved to:  {PLOTS_DIR}")
    print(f"✅ CSV saved to:    {RESULTS_DIR/'comparison.csv'}")
    print(f"\n🎉 PIPELINE COMPLETE!")
else:
    print("❌ No models were trained successfully.")
