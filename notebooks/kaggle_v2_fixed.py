# ============================================================================
# 🦴 Knee OA Detection — FIXED VERSION v2 (Higher Accuracy)
# ============================================================================
# KEY FIXES over v1:
#   - EarlyStopping patience: 7 → 20 (was stopping after 5 epochs!)
#   - ReduceLROnPlateau patience: 3 → 7
#   - Phase 1 epochs: 10 → 20
#   - Phase 2 epochs: 20 → 30
#   - Batch size: 16 → 32 (faster convergence)
#   - CLAHE preprocessing added
#   - Better Grad-CAM for nested backbones
#
# Prerequisites:
#   1. "+ Add Input" → "Knee Osteoarthritis Dataset with Severity" by shashwatwork
#   2. Settings → Accelerator → GPU P100 or T4
# ============================================================================

import os, sys, json, gc, warnings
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
from tensorflow.keras.applications import VGG16, ResNet50, DenseNet169, EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

warnings.filterwarnings("ignore")
print(f"TensorFlow  : {tf.__version__}")
print(f"GPU devices : {tf.config.list_physical_devices('GPU')}")

# ============================================================================
# CONFIG — tuned for full convergence
# ============================================================================
IMG_SIZE      = 224
BATCH_SIZE    = 32        # ← increased from 16
PHASE1_EPOCHS = 20        # ← increased from 10
PHASE2_EPOCHS = 30        # ← increased from 20
INITIAL_LR    = 1e-4
FINE_TUNE_LR  = 1e-5
PATIENCE_ES   = 20        # ← EarlyStopping: was 7, now 20
PATIENCE_LR   = 7         # ← ReduceLROnPlateau: was 3, now 7
SEED          = 42
NUM_CLASSES   = 5
CLASS_NAMES   = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]
USE_CLAHE     = True      # ← CLAHE preprocessing enabled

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
            TEST_DIR = root_p
        elif TRAIN_DIR is None:
            TRAIN_DIR = root_p

if TRAIN_DIR and not TEST_DIR:
    for cand in ["test","Test","val","Val"]:
        p = TRAIN_DIR.parent / cand
        if p.exists():
            TEST_DIR = p; break

if TRAIN_DIR is None:
    print("❌ Dataset not found!")
    for p in sorted(Path("/kaggle/input").rglob("*")):
        if p.is_dir(): print(f"  📁 {p}")
    raise RuntimeError("Add the dataset first.")

print(f"✅ Train : {TRAIN_DIR}")
print(f"✅ Test  : {TEST_DIR or 'None (using val split)'}")
for gd in sorted(TRAIN_DIR.iterdir()):
    if gd.is_dir():
        n = len(list(gd.iterdir()))
        print(f"   Grade {gd.name}: {n} images")

# ============================================================================
# CLAHE PREPROCESSING  (applied per-image inside the generator)
# ============================================================================
def apply_clahe(img_array):
    """Apply CLAHE to a single RGB image array (H,W,3) uint8."""
    gray  = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enh   = clahe.apply(gray)
    return cv2.cvtColor(enh, cv2.COLOR_GRAY2RGB)   # back to 3-channel

def clahe_preprocessor(img_array):
    """Wrapper: float32[0,1] → CLAHE → float32[0,1]."""
    uint8  = (img_array * 255).astype(np.uint8)
    enh    = apply_clahe(uint8)
    return enh.astype(np.float32) / 255.0

# ============================================================================
# DATA GENERATORS
# ============================================================================
def create_generators():
    preprocess_fn = clahe_preprocessor if USE_CLAHE else None

    train_gen_args = dict(
        rescale=1.0/255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        fill_mode="nearest",
        validation_split=0.15,
        preprocessing_function=preprocess_fn
    )
    val_gen_args = dict(
        rescale=1.0/255,
        validation_split=0.15,
        preprocessing_function=preprocess_fn
    )

    train_idg = ImageDataGenerator(**train_gen_args)
    val_idg   = ImageDataGenerator(**val_gen_args)

    train_gen = train_idg.flow_from_directory(
        str(TRAIN_DIR), target_size=(IMG_SIZE,IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode="categorical",
        subset="training", seed=SEED, shuffle=True)

    val_gen = val_idg.flow_from_directory(
        str(TRAIN_DIR), target_size=(IMG_SIZE,IMG_SIZE),
        batch_size=BATCH_SIZE, class_mode="categorical",
        subset="validation", seed=SEED, shuffle=False)

    if TEST_DIR and TEST_DIR.exists():
        test_idg = ImageDataGenerator(
            rescale=1.0/255,
            preprocessing_function=preprocess_fn)
        test_gen = test_idg.flow_from_directory(
            str(TEST_DIR), target_size=(IMG_SIZE,IMG_SIZE),
            batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False)
        print(f"\n✅ Train:{train_gen.samples} | Val:{val_gen.samples} | Test:{test_gen.samples}")
    else:
        test_gen = val_gen
        print(f"\n✅ Train:{train_gen.samples} | Val:{val_gen.samples} | (using val as test)")

    print(f"   Classes: {train_gen.class_indices}")
    return train_gen, val_gen, test_gen

# Visualise CLAHE effect on one image
def show_clahe_effect(data_dir):
    for gd in sorted(Path(data_dir).iterdir()):
        if gd.is_dir():
            imgs = list(gd.iterdir())
            if imgs:
                raw = cv2.imread(str(imgs[0]))
                raw_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                enh = apply_clahe(raw_rgb)
                fig, (a1,a2) = plt.subplots(1,2,figsize=(10,4))
                a1.imshow(raw_rgb); a1.set_title("Original"); a1.axis("off")
                a2.imshow(enh);     a2.set_title("CLAHE Enhanced"); a2.axis("off")
                plt.suptitle(f"CLAHE Effect — Grade {gd.name}", fontweight="bold")
                plt.tight_layout()
                plt.savefig(str(PLOTS_DIR/"clahe_comparison.png"), dpi=150, bbox_inches="tight")
                plt.show(); plt.close()
                break

if USE_CLAHE:
    print("\n🔬 CLAHE preprocessing demo:")
    show_clahe_effect(TRAIN_DIR)

train_gen, val_gen, test_gen = create_generators()

classes = np.unique(train_gen.classes)
weights = compute_class_weight("balanced", classes=classes, y=train_gen.classes)
class_weights = dict(zip(classes.astype(int), weights))
print(f"   Class weights: {{{', '.join(f'{k}:{v:.2f}' for k,v in class_weights.items())}}}")

# ============================================================================
# EDA PLOTS
# ============================================================================
def plot_class_dist(data_dir):
    stats = {gd.name: len(list(gd.iterdir()))
             for gd in sorted(Path(data_dir).iterdir()) if gd.is_dir()}
    total = sum(stats.values())
    descs = ["Normal","Doubtful","Mild","Moderate","Severe"]
    fig,ax = plt.subplots(figsize=(10,6))
    grades,counts = list(stats.keys()), list(stats.values())
    bars = ax.bar(grades, counts, color=sns.color_palette("viridis",len(grades)), edgecolor="black")
    for b,c in zip(bars,counts):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+20, str(c), ha="center",fontweight="bold")
    ax.set_xticks(range(len(grades)))
    ax.set_xticklabels([f"Grade {g}\n({d})" for g,d in zip(grades,descs[:len(grades)])])
    ax.set_xlabel("KL Grade",fontsize=13,fontweight="bold")
    ax.set_ylabel("Images",fontsize=13,fontweight="bold")
    ax.set_title("Dataset Class Distribution",fontsize=15,fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/"class_distribution.png"),dpi=150,bbox_inches="tight")
    plt.show(); plt.close()

def plot_samples(data_dir, n=3):
    gds = sorted([d for d in Path(data_dir).iterdir() if d.is_dir()])
    descs = {"0":"Normal","1":"Doubtful","2":"Mild","3":"Moderate","4":"Severe"}
    fig,axes = plt.subplots(len(gds),n,figsize=(4*n,4*len(gds)))
    if len(gds)==1: axes=axes.reshape(1,-1)
    for row,gd in enumerate(gds):
        imgs = sorted([f for f in gd.iterdir() if f.is_file()])
        for col in range(n):
            ax=axes[row,col]
            if col<len(imgs):
                img=cv2.imread(str(imgs[col]))
                if img is not None:
                    ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
            ax.axis("off")
            if col==0: ax.set_title(f"Grade {gd.name} ({descs.get(gd.name,'')})",
                                    fontsize=11,fontweight="bold")
    plt.suptitle("Sample Knee X-rays by KL Grade",fontsize=15,fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/"sample_images.png"),dpi=150,bbox_inches="tight")
    plt.show(); plt.close()

print("\n📊 EDA plots...")
plot_class_dist(TRAIN_DIR)
plot_samples(TRAIN_DIR)

# ============================================================================
# MODEL BUILDER
# ============================================================================
def build_model(backbone_fn, name):
    backbone = backbone_fn(weights="imagenet", include_top=False,
                           input_shape=(IMG_SIZE,IMG_SIZE,3))
    backbone.trainable = False

    x = layers.GlobalAveragePooling2D(name="gap")(backbone.output)
    x = layers.Dense(512, activation="relu",  name="fc1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Dropout(0.5, name="drop1")(x)
    x = layers.Dense(256, activation="relu",  name="fc2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Dropout(0.3, name="drop2")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = Model(inputs=backbone.input, outputs=out, name=f"{name}_classifier")
    model.compile(optimizer=tf.keras.optimizers.Adam(INITIAL_LR),
                  loss="categorical_crossentropy", metrics=["accuracy"])

    tr  = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    tot = model.count_params()
    print(f"  {name:15s}: {tot:>12,} total  |  {tr:>10,} trainable")
    return model

def unfreeze(model, unfreeze_from=None, num_layers=None):
    for layer in model.layers:
        layer.trainable = False
    if unfreeze_from:
        found = False
        for layer in model.layers:
            if layer.name.startswith(unfreeze_from): found=True
            if found and not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True
    elif num_layers:
        for layer in model.layers[-num_layers:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True
    # Always keep head trainable
    for layer in model.layers:
        if layer.name in ("fc1","fc2","predictions","bn1","bn2","gap","drop1","drop2"):
            layer.trainable = True
    model.compile(optimizer=tf.keras.optimizers.Adam(FINE_TUNE_LR),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    t = sum(1 for l in model.layers if l.trainable)
    print(f"  Fine-tune: {t} trainable layers, LR={FINE_TUNE_LR}")
    return model

MODEL_CONFIGS = {
    "vgg16":        {"fn": VGG16,         "unfreeze_from":"block5_conv1", "num_layers":None},
    "resnet50":     {"fn": ResNet50,      "unfreeze_from":"conv5_block1", "num_layers":None},
    "densenet169":  {"fn": DenseNet169,   "unfreeze_from":None,           "num_layers":40},
    "efficientnet": {"fn": EfficientNetB0,"unfreeze_from":None,           "num_layers":20},
}

# ============================================================================
# TRAINING
# ============================================================================
def make_callbacks(name, suffix="p1"):
    return [
        EarlyStopping(monitor="val_loss", patience=PATIENCE_ES,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=PATIENCE_LR,
                          min_lr=1e-8, verbose=1),
        ModelCheckpoint(str(MODELS_DIR/f"{name}_{suffix}.keras"),
                        save_best_only=True, monitor="val_accuracy",
                        mode="max", verbose=1),
    ]

def train_model(name, cfg):
    print(f"\n{'='*65}")
    print(f"  🏋️  {name.upper()}")
    print(f"{'='*65}")

    model = build_model(cfg["fn"], name)

    # Phase 1 — feature extraction
    print(f"\n── Phase 1: Feature Extraction (up to {PHASE1_EPOCHS} epochs) ──")
    h1 = model.fit(train_gen, epochs=PHASE1_EPOCHS, validation_data=val_gen,
                   class_weight=class_weights, callbacks=make_callbacks(name,"p1"),
                   verbose=1)

    # Phase 2 — fine-tuning
    history = dict(h1.history)
    print(f"\n── Phase 2: Fine-Tuning (up to {PHASE2_EPOCHS} epochs) ──")
    model = unfreeze(model, unfreeze_from=cfg.get("unfreeze_from"),
                     num_layers=cfg.get("num_layers"))
    h2 = model.fit(train_gen, epochs=PHASE2_EPOCHS, validation_data=val_gen,
                   class_weight=class_weights, callbacks=make_callbacks(name,"p2"),
                   verbose=1)
    for k in h2.history:
        history[k] = history.get(k,[]) + h2.history[k]

    model.save(str(MODELS_DIR/f"{name}_final.keras"))
    with open(str(MODELS_DIR/f"{name}_history.json"),"w") as f:
        json.dump({k:[float(v) for v in vs] for k,vs in history.items()},f)

    ep1 = len(h1.history["accuracy"])
    ep2 = len(h2.history["accuracy"])
    print(f"✅ {name.upper()} done! (Phase1={ep1} ep, Phase2={ep2} ep)")
    return model, history

def plot_history(h, name):
    fig,(a1,a2) = plt.subplots(1,2,figsize=(14,5))
    ep = range(1, len(h["accuracy"])+1)
    a1.plot(ep,h["accuracy"],"b-o",label="Train",ms=2,lw=1.5)
    a1.plot(ep,h["val_accuracy"],"r-o",label="Val",ms=2,lw=1.5)
    a1.set_title(f"{name.upper()} – Accuracy",fontweight="bold",fontsize=13)
    a1.set_xlabel("Epoch"); a1.set_ylabel("Accuracy")
    a1.legend(); a1.grid(alpha=0.3); a1.set_ylim([0,1])
    a2.plot(ep,h["loss"],"b-o",label="Train",ms=2,lw=1.5)
    a2.plot(ep,h["val_loss"],"r-o",label="Val",ms=2,lw=1.5)
    a2.set_title(f"{name.upper()} – Loss",fontweight="bold",fontsize=13)
    a2.set_xlabel("Epoch"); a2.set_ylabel("Loss")
    a2.legend(); a2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/f"{name}_history.png"),dpi=150,bbox_inches="tight")
    plt.show(); plt.close()

# ============================================================================
# EVALUATION
# ============================================================================
def evaluate(model, gen, name):
    print(f"\n📊 Evaluating {name.upper()}...")
    gen.reset()
    y_proba = model.predict(gen, verbose=1)
    y_pred  = np.argmax(y_proba, axis=1)
    y_true  = gen.classes[:len(y_pred)]

    acc = accuracy_score(y_true,y_pred)
    mf1 = f1_score(y_true,y_pred,average="macro",  zero_division=0)
    wf1 = f1_score(y_true,y_pred,average="weighted",zero_division=0)
    rep = classification_report(y_true,y_pred,target_names=CLASS_NAMES,digits=4,zero_division=0)
    cm  = confusion_matrix(y_true,y_pred)

    print(f"\n  Accuracy    : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Macro F1    : {mf1:.4f}")
    print(f"  Weighted F1 : {wf1:.4f}")
    print(rep)

    # Confusion matrix
    pct  = cm.astype("float") / cm.sum(axis=1,keepdims=True)*100
    ann  = np.empty_like(cm,dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ann[i,j]=f"{cm[i,j]}\n({pct[i,j]:.1f}%)"
    fig,ax=plt.subplots(figsize=(10,8))
    sns.heatmap(cm,annot=ann,fmt="",cmap="Blues",
                xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,ax=ax)
    ax.set_xlabel("Predicted",fontsize=13,fontweight="bold")
    ax.set_ylabel("True",fontsize=13,fontweight="bold")
    ax.set_title(f"Confusion Matrix – {name.upper()}",fontsize=15,fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/f"{name}_cm.png"),dpi=150,bbox_inches="tight")
    plt.show(); plt.close()

    # ROC
    yb = label_binarize(y_true,classes=range(NUM_CLASSES))
    fig,ax=plt.subplots(figsize=(10,8))
    clrs=plt.cm.viridis(np.linspace(0,0.9,NUM_CLASSES))
    for i in range(NUM_CLASSES):
        fpr,tpr,_=roc_curve(yb[:,i],y_proba[:len(y_true),i])
        ax.plot(fpr,tpr,color=clrs[i],lw=2,label=f"{CLASS_NAMES[i]} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0,1],[0,1],"k--",alpha=0.5)
    ax.set_xlabel("FPR",fontweight="bold"); ax.set_ylabel("TPR",fontweight="bold")
    ax.set_title(f"ROC – {name.upper()}",fontsize=15,fontweight="bold")
    ax.legend(fontsize=10); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/f"{name}_roc.png"),dpi=150,bbox_inches="tight")
    plt.show(); plt.close()

    return {"accuracy":acc,"macro_f1":mf1,"weighted_f1":wf1,
            "y_true":y_true,"y_pred":y_pred,"y_proba":y_proba,"cm":cm}

# ============================================================================
# GRAD-CAM
# ============================================================================
def get_last_conv(model):
    """Safely find last Conv2D in model or nested backbone."""
    for layer in reversed(model.layers):
        if hasattr(layer,"layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub,tf.keras.layers.Conv2D) and len(sub.output_shape)==4:
                    return sub
        if isinstance(layer,tf.keras.layers.Conv2D):
            return layer
    return None

def make_gradcam(model, img_batch, pred_cls):
    lconv = get_last_conv(model)
    if lconv is None:
        return np.zeros((IMG_SIZE,IMG_SIZE),dtype=np.float32)
    try:
        gm = tf.keras.Model(inputs=model.input, outputs=[lconv.output,model.output])
        with tf.GradientTape() as tape:
            co,preds = gm(img_batch,training=False)
            loss = preds[:,pred_cls]
        grads   = tape.gradient(loss,co)
        if grads is None: return np.zeros((IMG_SIZE,IMG_SIZE),dtype=np.float32)
        pooled  = tf.reduce_mean(grads,axis=(0,1,2))
        heatmap = co[0] @ pooled[...,tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap,0)/(tf.math.reduce_max(heatmap)+1e-8)
        return heatmap.numpy()
    except Exception as e:
        print(f"  Grad-CAM error: {e}")
        return np.zeros((IMG_SIZE,IMG_SIZE),dtype=np.float32)

def show_gradcam_grid(model, name, data_dir):
    gds = sorted([d for d in Path(data_dir).iterdir() if d.is_dir()])
    fig,axes = plt.subplots(len(gds),3,figsize=(12,4*len(gds)))
    if len(gds)==1: axes=axes.reshape(1,-1)
    for row,gd in enumerate(gds):
        imgs=[f for f in gd.iterdir() if f.is_file()]
        if not imgs: continue
        img=cv2.imread(str(imgs[0]))
        if img is None: continue
        rgb   = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        rsz   = cv2.resize(rgb,(IMG_SIZE,IMG_SIZE))
        norm  = rsz.astype(np.float32)/255.0
        batch = np.expand_dims(norm,0)

        pred   = model.predict(batch,verbose=0)
        pc     = int(np.argmax(pred[0]))
        conf   = pred[0][pc]
        hm     = make_gradcam(model,batch,pc)
        hm_rs  = cv2.resize(hm,(IMG_SIZE,IMG_SIZE))
        hm_col = plt.cm.jet(hm_rs)[:,:,:3]
        overlay= np.clip(0.6*norm+0.4*hm_col,0,1)

        axes[row,0].imshow(norm)
        axes[row,0].set_title(f"True: Grade {gd.name}",fontweight="bold"); axes[row,0].axis("off")
        axes[row,1].imshow(hm_rs,cmap="jet")
        axes[row,1].set_title("Grad-CAM Heatmap"); axes[row,1].axis("off")
        axes[row,2].imshow(overlay)
        axes[row,2].set_title(f"Pred: {CLASS_NAMES[pc]} ({conf:.0%})"); axes[row,2].axis("off")

    plt.suptitle(f"Grad-CAM – {name.upper()}",fontsize=15,fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/f"{name}_gradcam.png"),dpi=150,bbox_inches="tight")
    plt.show(); plt.close()

# ============================================================================
# 🚀 MAIN PIPELINE
# ============================================================================
all_results   = {}
all_histories = {}

for mname, cfg in MODEL_CONFIGS.items():
    try:
        model, hist = train_model(mname, cfg)
        all_histories[mname] = hist
        plot_history(hist, mname)

        res = evaluate(model, test_gen, mname)
        all_results[mname] = res

        try:
            sdir = TEST_DIR if (TEST_DIR and TEST_DIR.exists()) else TRAIN_DIR
            show_gradcam_grid(model, mname, sdir)
        except Exception as e:
            print(f"  Grad-CAM skipped: {e}")

        del model
        tf.keras.backend.clear_session()
        gc.collect()
        print(f"🧹 GPU cleared after {mname}\n")

    except Exception as e:
        print(f"\n❌ {mname} FAILED: {e}")
        import traceback; traceback.print_exc()
        tf.keras.backend.clear_session(); gc.collect()

# ============================================================================
# 📊 FINAL COMPARISON TABLE + CHART
# ============================================================================
if all_results:
    print(f"\n{'='*65}")
    print(f"  📊 FINAL RESULTS")
    print(f"{'='*65}")

    rows = [{
        "Model":       n.upper(),
        "Accuracy":    r["accuracy"],
        "Macro F1":    r["macro_f1"],
        "Weighted F1": r["weighted_f1"],
    } for n,r in all_results.items()]

    df = pd.DataFrame(rows).sort_values("Accuracy",ascending=False)
    print(df.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    df.to_csv(str(RESULTS_DIR/"comparison.csv"),index=False)

    # Bar chart
    fig,ax = plt.subplots(figsize=(12,6))
    ml  = df["Model"].tolist()
    x   = np.arange(len(ml))
    w   = 0.25
    mets = ["Accuracy","Macro F1","Weighted F1"]
    cols = ["#2196F3","#4CAF50","#FF9800"]
    for i,(m,c) in enumerate(zip(mets,cols)):
        vals = df[m].tolist()
        bars = ax.bar(x+i*w,vals,w,label=m,color=c,edgecolor="black",lw=0.5)
        for b,v in zip(bars,vals):
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.005,
                    f"{v:.3f}",ha="center",fontsize=9,fontweight="bold")
    ax.set_xticks(x+w); ax.set_xticklabels(ml,fontsize=11)
    ax.set_ylabel("Score",fontsize=13,fontweight="bold")
    ax.set_title("Model Performance Comparison",fontsize=15,fontweight="bold")
    ax.legend(fontsize=11); ax.set_ylim([0,1.15]); ax.grid(True,axis="y",alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(PLOTS_DIR/"comparison.png"),dpi=150,bbox_inches="tight")
    plt.show(); plt.close()

    print(f"\n✅ Models  → {MODELS_DIR}")
    print(f"✅ Plots   → {PLOTS_DIR}")
    print(f"✅ CSV     → {RESULTS_DIR/'comparison.csv'}")
    print(f"\n🎉 PIPELINE COMPLETE!")
else:
    print("❌ No models trained successfully.")
