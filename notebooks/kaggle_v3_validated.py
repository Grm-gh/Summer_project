# ============================================================================
# 🦴 Knee OA Detection — v3 VALIDATED (No Known Errors)
# ============================================================================
# FIXES vs v2:
#   - Each model uses its OWN correct preprocess_input (not shared rescale)
#   - EfficientNetB0 now gets correct [0-255] input  ← was 17% in v1/v2!
#   - CLAHE applied before model-specific preprocessing (correct order)
#   - Generators recreated per model (correct preprocessing per architecture)
#   - All major try/except blocks added for safety
#
# Prerequisites:
#   1. "+ Add Input" → "Knee Osteoarthritis Dataset with Severity" by shashwatwork
#   2. Settings → Accelerator → GPU P100 or T4
# ============================================================================

import os, json, gc, warnings
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc, f1_score)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import (
    VGG16, ResNet50, DenseNet169, EfficientNetB0,
    vgg16, resnet50, densenet, efficientnet
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

warnings.filterwarnings("ignore")
print(f"TensorFlow  : {tf.__version__}")
print(f"GPU devices : {tf.config.list_physical_devices('GPU')}")

# ============================================================================
# CONFIG
# ============================================================================
IMG_SIZE      = 224
BATCH_SIZE    = 32
PHASE1_EPOCHS = 20
PHASE2_EPOCHS = 30
INITIAL_LR    = 1e-4
FINE_TUNE_LR  = 1e-5
PATIENCE_ES   = 20    # was 7 in v1 → stopped after 5 epochs!
PATIENCE_LR   = 7
SEED          = 42
NUM_CLASSES   = 5
CLASS_NAMES   = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]
USE_CLAHE     = True

RESULTS_DIR = Path("/kaggle/working/results")
MODELS_DIR  = RESULTS_DIR / "models"
PLOTS_DIR   = RESULTS_DIR / "plots"
for d in [RESULTS_DIR, MODELS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATASET PATH — robust auto-detection
# ============================================================================
print("\n🔍 Locating dataset...")
TRAIN_DIR = None
TEST_DIR  = None

for root, dirs, files in os.walk("/kaggle/input"):
    grade_folders = [d for d in dirs if d in ("0","1","2","3","4")]
    if len(grade_folders) >= 3:
        root_p = Path(root)
        pname  = root_p.name.lower()
        if pname in ("train","training"):
            TRAIN_DIR = root_p
        elif pname in ("test","testing","val","validation"):
            TEST_DIR  = root_p
        elif TRAIN_DIR is None:
            TRAIN_DIR = root_p

if TRAIN_DIR and not TEST_DIR:
    for cand in ["test","Test","val","Val"]:
        p = TRAIN_DIR.parent / cand
        if p.exists():
            TEST_DIR = p
            break

if TRAIN_DIR is None:
    print("❌ Dataset not found! Available paths:")
    for p in sorted(Path("/kaggle/input").rglob("*")):
        if p.is_dir(): print(f"  📁 {p}")
    raise RuntimeError("Please add the knee OA dataset before running.")

print(f"✅ Train : {TRAIN_DIR}")
print(f"✅ Test  : {TEST_DIR or 'None — will use val split'}")
for gd in sorted(TRAIN_DIR.iterdir()):
    if gd.is_dir():
        n = len([f for f in gd.iterdir() if f.is_file()])
        print(f"   Grade {gd.name}: {n} images")

# ============================================================================
# CLAHE HELPER
# ============================================================================
def apply_clahe(img_rgb_uint8):
    """Apply CLAHE to a uint8 RGB image. Returns uint8 RGB."""
    gray  = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enh   = clahe.apply(gray)
    return cv2.cvtColor(enh, cv2.COLOR_GRAY2RGB)

# ============================================================================
# MODEL-SPECIFIC PREPROCESSING FUNCTIONS
# Each returns float32 expected by its backbone.
# ImageDataGenerator will call these AFTER loading (raw uint8 scaled to 0-255
# by NOT using rescale). We handle all scaling here.
# ============================================================================

def make_preprocess_fn(model_name, use_clahe=True):
    """
    Returns a preprocessing function for the given model.
    Input: float32 array with values in [0, 255] (no rescale in generator).
    Output: float32 array in the correct range for each model.
    """
    preprocess_map = {
        "vgg16":        vgg16.preprocess_input,       # BGR, mean-subtracted
        "resnet50":     resnet50.preprocess_input,    # BGR, mean-subtracted
        "densenet169":  densenet.preprocess_input,    # [0,1] then normalized
        "efficientnet": efficientnet.preprocess_input,# [0,255] → [-1,1]
    }
    model_preprocess = preprocess_map[model_name]

    def fn(img_float):
        # img_float is float32 in [0, 255] (no rescale applied by generator)
        img_uint8 = img_float.astype(np.uint8)

        if use_clahe:
            img_uint8 = apply_clahe(img_uint8)

        # Apply model-specific preprocessing (expects [0,255] input)
        return model_preprocess(img_uint8.astype(np.float32))

    return fn


# ============================================================================
# DATA GENERATORS — recreated per model with correct preprocessing
# ============================================================================
def create_generators(model_name):
    """Create train, val, test generators with model-specific preprocessing."""
    preprocess_fn = make_preprocess_fn(model_name, use_clahe=USE_CLAHE)

    # NOTE: rescale=None (no division by 255) — preprocessing_function handles it
    train_idg = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode="nearest",
        validation_split=0.15,
        preprocessing_function=preprocess_fn
    )
    val_idg = ImageDataGenerator(
        validation_split=0.15,
        preprocessing_function=preprocess_fn
    )

    train_gen = train_idg.flow_from_directory(
        str(TRAIN_DIR), target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode="categorical",
        subset="training", seed=SEED, shuffle=True
    )
    val_gen = val_idg.flow_from_directory(
        str(TRAIN_DIR), target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode="categorical",
        subset="validation", seed=SEED, shuffle=False
    )

    if TEST_DIR and Path(TEST_DIR).exists():
        test_idg  = ImageDataGenerator(preprocessing_function=preprocess_fn)
        test_gen  = test_idg.flow_from_directory(
            str(TEST_DIR), target_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False
        )
    else:
        test_gen = val_gen

    print(f"   [{model_name}] Train:{train_gen.samples} | "
          f"Val:{val_gen.samples} | Test:{test_gen.samples}")
    return train_gen, val_gen, test_gen


# Class weights (computed once from train dir without preprocessing)
_tmp_idg = ImageDataGenerator(validation_split=0.15)
_tmp_gen = _tmp_idg.flow_from_directory(
    str(TRAIN_DIR), target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode="categorical",
    subset="training", seed=SEED
)
_classes = np.unique(_tmp_gen.classes)
_weights = compute_class_weight("balanced", classes=_classes, y=_tmp_gen.classes)
CLASS_WEIGHTS = dict(zip(_classes.astype(int), _weights))
del _tmp_gen, _tmp_idg
print(f"   Class weights: {{{', '.join(f'{k}:{v:.2f}' for k,v in CLASS_WEIGHTS.items())}}}")

# ============================================================================
# EDA PLOTS (run once)
# ============================================================================
def plot_class_dist():
    stats = {}
    for gd in sorted(TRAIN_DIR.iterdir()):
        if gd.is_dir():
            stats[gd.name] = len([f for f in gd.iterdir() if f.is_file()])
    descs = ["Normal","Doubtful","Mild","Moderate","Severe"]
    grades, counts = list(stats.keys()), list(stats.values())
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(grades, counts,
                  color=sns.color_palette("viridis", len(grades)), edgecolor="black")
    for b, c in zip(bars, counts):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+20,
                str(c), ha="center", fontweight="bold")
    ax.set_xticks(range(len(grades)))
    ax.set_xticklabels([f"Grade {g}\n({d})"
                        for g, d in zip(grades, descs[:len(grades)])])
    ax.set_xlabel("KL Grade", fontsize=13, fontweight="bold")
    ax.set_ylabel("Images",   fontsize=13, fontweight="bold")
    ax.set_title("Dataset Class Distribution", fontsize=15, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/"class_distribution.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()
    print(f"   Total images: {sum(counts)}")

def plot_samples(n=3):
    gds   = sorted([d for d in TRAIN_DIR.iterdir() if d.is_dir()])
    descs = {"0":"Normal","1":"Doubtful","2":"Mild","3":"Moderate","4":"Severe"}
    fig, axes = plt.subplots(len(gds), n, figsize=(4*n, 4*len(gds)))
    if len(gds) == 1: axes = axes.reshape(1, -1)
    for row, gd in enumerate(gds):
        imgs = sorted([f for f in gd.iterdir() if f.is_file()])
        for col in range(n):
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

def plot_clahe_demo():
    for gd in sorted(TRAIN_DIR.iterdir()):
        if gd.is_dir():
            imgs = [f for f in gd.iterdir() if f.is_file()]
            if not imgs: continue
            raw = cv2.imread(str(imgs[0]))
            if raw is None: continue
            rgb  = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            enh  = apply_clahe(rgb)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
            a1.imshow(rgb); a1.set_title("Original X-ray");         a1.axis("off")
            a2.imshow(enh); a2.set_title("CLAHE Enhanced");         a2.axis("off")
            plt.suptitle(f"CLAHE Effect — Grade {gd.name}", fontweight="bold")
            plt.tight_layout()
            plt.savefig(str(PLOTS_DIR/"clahe_demo.png"), dpi=150, bbox_inches="tight")
            plt.show(); plt.close()
            break

print("\n📊 EDA Plots...")
plot_class_dist()
plot_samples()
if USE_CLAHE:
    plot_clahe_demo()

# ============================================================================
# MODEL BUILDER
# ============================================================================
def build_model(backbone_fn, name):
    backbone = backbone_fn(weights="imagenet", include_top=False,
                           input_shape=(IMG_SIZE, IMG_SIZE, 3))
    backbone.trainable = False  # freeze all backbone layers

    x   = layers.GlobalAveragePooling2D(name="gap")(backbone.output)
    x   = layers.Dense(512, activation="relu",  name="fc1")(x)
    x   = layers.BatchNormalization(name="bn1")(x)
    x   = layers.Dropout(0.5, name="drop1")(x)
    x   = layers.Dense(256, activation="relu",  name="fc2")(x)
    x   = layers.BatchNormalization(name="bn2")(x)
    x   = layers.Dropout(0.3, name="drop2")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = Model(inputs=backbone.input, outputs=out,
                  name=f"{name}_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(INITIAL_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    tr  = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    tot = model.count_params()
    print(f"   {name:15s}: {tot:>12,} total  |  {tr:>10,} trainable")
    return model


def unfreeze(model, unfreeze_from=None, num_layers=None):
    # Freeze everything first
    for layer in model.layers:
        layer.trainable = False

    # Unfreeze top layers by name prefix or count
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
    HEAD = ("fc1","fc2","predictions","bn1","bn2","gap","drop1","drop2")
    for layer in model.layers:
        if layer.name in HEAD:
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(FINE_TUNE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    t = sum(1 for l in model.layers if l.trainable)
    print(f"   Fine-tune: {t} trainable layers, LR={FINE_TUNE_LR}")
    return model


# ============================================================================
# MODEL CONFIGS — each has correct backbone + unfreeze strategy
# ============================================================================
MODEL_CONFIGS = {
    "vgg16": {
        "fn":            VGG16,
        "unfreeze_from": "block5_conv1",   # last conv block
        "num_layers":    None,
    },
    "resnet50": {
        "fn":            ResNet50,
        "unfreeze_from": "conv5_block1",   # last residual stage
        "num_layers":    None,
    },
    "densenet169": {
        "fn":            DenseNet169,
        "unfreeze_from": None,
        "num_layers":    40,               # ~last dense block
    },
    "efficientnet": {
        "fn":            EfficientNetB0,
        "unfreeze_from": None,
        "num_layers":    20,               # top layers
    },
}

# ============================================================================
# TRAINING
# ============================================================================
def make_callbacks(name, tag):
    return [
        EarlyStopping(monitor="val_loss", patience=PATIENCE_ES,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=PATIENCE_LR, min_lr=1e-8, verbose=1),
        ModelCheckpoint(str(MODELS_DIR / f"{name}_{tag}.keras"),
                        save_best_only=True, monitor="val_accuracy",
                        mode="max", verbose=1),
    ]


def train_model(name, cfg, train_gen, val_gen):
    print(f"\n{'='*65}")
    print(f"  🏋️  TRAINING: {name.upper()}")
    print(f"{'='*65}")

    model = build_model(cfg["fn"], name)

    # Phase 1 — classification head only
    print(f"\n── Phase 1: Feature Extraction (up to {PHASE1_EPOCHS} epochs) ──")
    h1 = model.fit(
        train_gen, epochs=PHASE1_EPOCHS, validation_data=val_gen,
        class_weight=CLASS_WEIGHTS, callbacks=make_callbacks(name, "p1"),
        verbose=1
    )

    # Phase 2 — partial backbone unfreeze
    print(f"\n── Phase 2: Fine-Tuning (up to {PHASE2_EPOCHS} epochs) ──")
    model = unfreeze(model,
                     unfreeze_from=cfg.get("unfreeze_from"),
                     num_layers=cfg.get("num_layers"))
    h2 = model.fit(
        train_gen, epochs=PHASE2_EPOCHS, validation_data=val_gen,
        class_weight=CLASS_WEIGHTS, callbacks=make_callbacks(name, "p2"),
        verbose=1
    )

    # Merge histories
    history = dict(h1.history)
    for k in h2.history:
        history[k] = history.get(k, []) + h2.history[k]

    model.save(str(MODELS_DIR / f"{name}_final.keras"))
    with open(str(MODELS_DIR / f"{name}_history.json"), "w") as f:
        json.dump({k: [float(v) for v in vs] for k, vs in history.items()}, f)

    ep1, ep2 = len(h1.history["accuracy"]), len(h2.history["accuracy"])
    best_val  = max(history["val_accuracy"])
    print(f"✅ {name.upper()} — Phase1={ep1}ep, Phase2={ep2}ep, "
          f"Best val_acc={best_val:.4f}")
    return model, history


def plot_history(h, name):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    ep = range(1, len(h["accuracy"])+1)
    a1.plot(ep, h["accuracy"],     "b-o", label="Train", ms=2, lw=1.5)
    a1.plot(ep, h["val_accuracy"], "r-o", label="Val",   ms=2, lw=1.5)
    a1.axvline(PHASE1_EPOCHS, color="gray", linestyle="--", alpha=0.5,
               label="Phase 1→2")
    a1.set_title(f"{name.upper()} – Accuracy", fontweight="bold", fontsize=13)
    a1.set_xlabel("Epoch"); a1.set_ylabel("Accuracy")
    a1.legend(); a1.grid(alpha=0.3); a1.set_ylim([0, 1])

    a2.plot(ep, h["loss"],     "b-o", label="Train", ms=2, lw=1.5)
    a2.plot(ep, h["val_loss"], "r-o", label="Val",   ms=2, lw=1.5)
    a2.axvline(PHASE1_EPOCHS, color="gray", linestyle="--", alpha=0.5,
               label="Phase 1→2")
    a2.set_title(f"{name.upper()} – Loss", fontweight="bold", fontsize=13)
    a2.set_xlabel("Epoch"); a2.set_ylabel("Loss")
    a2.legend(); a2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / f"{name}_history.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

# ============================================================================
# EVALUATION
# ============================================================================
def evaluate(model, gen, name):
    print(f"\n📊 Evaluating {name.upper()}...")
    gen.reset()
    y_proba = model.predict(gen, verbose=1)
    y_pred  = np.argmax(y_proba, axis=1)
    y_true  = gen.classes[:len(y_pred)]   # match length

    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro",   zero_division=0)
    wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    rep = classification_report(y_true, y_pred,
                                 target_names=CLASS_NAMES,
                                 digits=4, zero_division=0)
    cm  = confusion_matrix(y_true, y_pred)

    print(f"\n  {'─'*40}")
    print(f"  Accuracy    : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Macro F1    : {mf1:.4f}")
    print(f"  Weighted F1 : {wf1:.4f}")
    print(f"  {'─'*40}")
    print(rep)

    # Confusion matrix
    pct = cm.astype("float") / cm.sum(axis=1, keepdims=True) * 100
    ann = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ann[i, j] = f"{cm[i,j]}\n({pct[i,j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=ann, fmt="", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted", fontsize=13, fontweight="bold")
    ax.set_ylabel("True",      fontsize=13, fontweight="bold")
    ax.set_title(f"Confusion Matrix – {name.upper()}",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / f"{name}_cm.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    # ROC curves
    yb = label_binarize(y_true, classes=range(NUM_CLASSES))
    fig, ax = plt.subplots(figsize=(10, 8))
    clrs = plt.cm.viridis(np.linspace(0, 0.9, NUM_CLASSES))
    for i in range(NUM_CLASSES):
        fpr, tpr, _ = roc_curve(yb[:, i], y_proba[:len(y_true), i])
        ax.plot(fpr, tpr, color=clrs[i], lw=2,
                label=f"{CLASS_NAMES[i]} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontweight="bold")
    ax.set_ylabel("True Positive Rate",  fontweight="bold")
    ax.set_title(f"ROC Curves – {name.upper()}",
                 fontsize=15, fontweight="bold")
    ax.legend(fontsize=10); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / f"{name}_roc.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    return {"accuracy": acc, "macro_f1": mf1, "weighted_f1": wf1,
            "y_true": y_true, "y_pred": y_pred, "y_proba": y_proba, "cm": cm}

# ============================================================================
# GRAD-CAM
# ============================================================================
def get_last_conv(model):
    """Find last Conv2D layer, searching inside nested sub-models too."""
    for layer in reversed(model.layers):
        # Check inside nested functional models (backbone)
        if hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if (isinstance(sub, tf.keras.layers.Conv2D)
                        and len(sub.output_shape) == 4):
                    return sub
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
    return None


def make_gradcam(model, img_batch, pred_cls):
    lconv = get_last_conv(model)
    if lconv is None:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    try:
        gm = tf.keras.Model(inputs=model.input,
                            outputs=[lconv.output, model.output])
        with tf.GradientTape() as tape:
            co, preds = gm(img_batch, training=False)
            loss = preds[:, pred_cls]
        grads = tape.gradient(loss, co)
        if grads is None:
            return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
        pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = co[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception as e:
        print(f"  Grad-CAM internal error: {e}")
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)


def show_gradcam_grid(model, name, data_dir):
    gds = sorted([d for d in Path(data_dir).iterdir() if d.is_dir()])
    fig, axes = plt.subplots(len(gds), 3, figsize=(12, 4*len(gds)))
    if len(gds) == 1: axes = axes.reshape(1, -1)

    for row, gd in enumerate(gds):
        imgs = [f for f in gd.iterdir() if f.is_file()]
        if not imgs: continue
        raw = cv2.imread(str(imgs[0]))
        if raw is None: continue

        # Preprocess for display (raw RGB, normalised)
        rgb_uint8 = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        rsz_uint8 = cv2.resize(rgb_uint8, (IMG_SIZE, IMG_SIZE))
        display   = rsz_uint8.astype(np.float32) / 255.0   # for display only

        # Preprocess for model (same as training)
        preprocess_fn = make_preprocess_fn(name, use_clahe=USE_CLAHE)
        model_input   = preprocess_fn(rsz_uint8.astype(np.float32))
        batch         = np.expand_dims(model_input, 0)

        pred   = model.predict(batch, verbose=0)
        pc     = int(np.argmax(pred[0]))
        conf   = pred[0][pc]
        hm     = make_gradcam(model, batch, pc)
        hm_rs  = cv2.resize(hm, (IMG_SIZE, IMG_SIZE))
        hm_col = plt.cm.jet(hm_rs)[:, :, :3]
        overlay = np.clip(0.6 * display + 0.4 * hm_col, 0, 1)

        axes[row, 0].imshow(display)
        axes[row, 0].set_title(f"True: Grade {gd.name}", fontweight="bold")
        axes[row, 0].axis("off")
        axes[row, 1].imshow(hm_rs, cmap="jet")
        axes[row, 1].set_title("Grad-CAM Heatmap")
        axes[row, 1].axis("off")
        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title(f"Pred: {CLASS_NAMES[pc]} ({conf:.0%})")
        axes[row, 2].axis("off")

    plt.suptitle(f"Grad-CAM – {name.upper()}", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / f"{name}_gradcam.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

# ============================================================================
# 🚀 MAIN PIPELINE
# ============================================================================
all_results   = {}
all_histories = {}

for mname, cfg in MODEL_CONFIGS.items():
    try:
        print(f"\n{'#'*65}")
        print(f"  MODEL: {mname.upper()}")
        print(f"{'#'*65}")

        # Create model-specific generators
        train_gen, val_gen, test_gen = create_generators(mname)

        # Train
        model, hist = train_model(mname, cfg, train_gen, val_gen)
        all_histories[mname] = hist
        plot_history(hist, mname)

        # Evaluate
        res = evaluate(model, test_gen, mname)
        all_results[mname] = res

        # Grad-CAM
        try:
            sdir = TEST_DIR if (TEST_DIR and Path(TEST_DIR).exists()) else TRAIN_DIR
            show_gradcam_grid(model, mname, sdir)
        except Exception as e:
            print(f"  ⚠️  Grad-CAM skipped for {mname}: {e}")

        # Free GPU memory before next model
        del model, train_gen, val_gen, test_gen
        tf.keras.backend.clear_session()
        gc.collect()
        print(f"\n🧹 GPU memory cleared after {mname}")

    except Exception as e:
        print(f"\n❌ {mname.upper()} FAILED: {e}")
        import traceback; traceback.print_exc()
        tf.keras.backend.clear_session()
        gc.collect()
        continue   # move on to next model

# ============================================================================
# 📊 FINAL COMPARISON
# ============================================================================
if all_results:
    print(f"\n{'='*65}")
    print(f"  📊 FINAL RESULTS SUMMARY")
    print(f"{'='*65}")

    rows = [{
        "Model":       n.upper(),
        "Accuracy":    r["accuracy"],
        "Macro F1":    r["macro_f1"],
        "Weighted F1": r["weighted_f1"],
    } for n, r in all_results.items()]

    df = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    df.to_csv(str(RESULTS_DIR / "comparison.csv"), index=False)

    # Bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    ml   = df["Model"].tolist()
    x    = np.arange(len(ml))
    w    = 0.25
    mets = ["Accuracy", "Macro F1", "Weighted F1"]
    cols = ["#2196F3", "#4CAF50", "#FF9800"]
    for i, (m, c) in enumerate(zip(mets, cols)):
        vals = df[m].tolist()
        bars = ax.bar(x + i*w, vals, w, label=m, color=c,
                      edgecolor="black", lw=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, b.get_height()+0.005,
                    f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x + w); ax.set_xticklabels(ml, fontsize=11)
    ax.set_ylabel("Score", fontsize=13, fontweight="bold")
    ax.set_title("Model Performance Comparison", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11); ax.set_ylim([0, 1.15])
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR / "comparison.png"), dpi=150, bbox_inches="tight")
    plt.show(); plt.close()

    best = df.iloc[0]
    print(f"\n🏆 Best model: {best['Model']} "
          f"(Accuracy={best['Accuracy']:.4f}, Macro F1={best['Macro F1']:.4f})")
    print(f"\n✅ Models → {MODELS_DIR}")
    print(f"✅ Plots  → {PLOTS_DIR}")
    print(f"✅ CSV    → {RESULTS_DIR/'comparison.csv'}")
    print(f"\n🎉 PIPELINE COMPLETE!")
else:
    print("\n❌ No models completed successfully.")
