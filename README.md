# 🦴 Knee Osteoarthritis Detection Using Deep Learning

A comparative study of four CNN architectures for automated **Kellgren-Lawrence (KL) grade classification** from knee X-ray images using transfer learning, CLAHE preprocessing, and Grad-CAM explainability.

---

## 📊 Results

| Model | Accuracy | Macro F1 | Weighted F1 |
|-------|----------|----------|-------------|
| **VGG-16** 🏆 | **61.59%** | **0.6263** | **0.6090** |
| ResNet-50 | 57.25% | 0.5981 | 0.5824 |
| EfficientNet-B0 | 53.02% | 0.5174 | 0.5266 |
| DenseNet-169 | 52.17% | 0.5091 | 0.5076 |

### Model Comparison
<p align="center">
  <img src="results/plots/comparison.png" alt="Model Comparison" width="700"/>
</p>

### Grad-CAM Visualizations
The model correctly focuses on the **tibio-femoral joint space** — the anatomically relevant region for KL grading:
<p align="center">
  <img src="results/plots/vgg16_gradcam.png" alt="VGG16 Grad-CAM" width="600"/>
</p>

---

## 📋 Overview

This project implements and compares **four state-of-the-art CNN architectures** for knee OA severity classification:

| Model | Parameters | Architecture Highlights |
|-------|-----------|------------------------|
| **VGG-16** | ~138M | Simple, deep, sequential convolutions |
| **ResNet-50** | ~25.6M | Skip connections for better gradient flow |
| **DenseNet-169** | ~14.3M | Dense connectivity, feature reuse |
| **EfficientNet-B0** | ~5.3M | Compound scaling, most efficient |

### KL Grading System

| Grade | Severity | Description |
|-------|----------|-------------|
| 0 | Normal | No radiographic features of OA |
| 1 | Doubtful | Possible osteophytic lipping |
| 2 | Mild | Definite osteophytes, possible joint space narrowing |
| 3 | Moderate | Multiple osteophytes, definite narrowing, sclerosis |
| 4 | Severe | Large osteophytes, marked narrowing, bone deformity |

---

## 🏗️ Project Structure

```
summer_project/
├── config.py                       # Hyperparameters and paths
├── main.py                         # Local training orchestrator
├── requirements.txt                # Dependencies
├── notebooks/
│   ├── kaggle_all_in_one.py        # Kaggle notebook v1 (initial run)
│   └── kaggle_v3_validated.py      # Kaggle notebook v3 (final, validated)
├── src/
│   ├── preprocessing.py            # CLAHE, resize, normalize
│   ├── dataset.py                  # Data loading & augmentation
│   ├── models/
│   │   ├── vgg16_model.py          # VGG-16 architecture
│   │   ├── resnet50_model.py       # ResNet-50 architecture
│   │   ├── densenet169_model.py    # DenseNet-169 architecture
│   │   └── efficientnet_model.py   # EfficientNet-B0 architecture
│   ├── train.py                    # Training pipeline
│   ├── evaluate.py                 # Metrics & evaluation
│   └── gradcam.py                  # Grad-CAM visualization
├── results/
│   ├── comparison.csv              # Final metrics
│   ├── models/                     # Saved .keras weights (git-ignored)
│   └── plots/                      # All visualizations
├── docs/
│   └── report.md                   # Full research report
└── website/                        # Project showcase website
```

---

## 🚀 Quick Start

### Run on Kaggle (Recommended)
1. Create a new Kaggle Notebook
2. **"+ Add Input"** → Search **"Knee Osteoarthritis Dataset with Severity Grading"** by shashwatwork
3. **Settings** → **Accelerator** → **GPU P100**
4. **Settings** → **Internet** → **ON**
5. Paste contents of `notebooks/kaggle_v3_validated.py` into a cell
6. Click **▶ Run All** (~3 hours)

### Local Setup
```bash
pip install -r requirements.txt
python main.py
```

---

## 📊 Dataset

**Knee Osteoarthritis Dataset with Severity Grading** ([Kaggle](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity))
- ~8,000 knee X-ray images
- 5 classes (KL grades 0–4)
- Imbalanced class distribution (Grade 0–1 most common)

---

## 🔬 Methodology

### Preprocessing Pipeline
```
Raw X-ray → CLAHE Enhancement → Resize (224×224) → Model-Specific Normalization
```
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization) improves feature visibility in X-rays
- Each model receives its **own correct** `preprocess_input` (VGG/ResNet: BGR mean-subtraction, EfficientNet: [-1,1], DenseNet: [0,1] normalized)

### Two-Phase Transfer Learning
| Phase | Backbone | Learning Rate | Max Epochs | Purpose |
|-------|----------|--------------|------------|---------|
| Phase 1 | Frozen | 1×10⁻⁴ | 20 | Train classification head |
| Phase 2 | Partially unfrozen | 1×10⁻⁵ | 30 | Fine-tune backbone + head |

### Key Training Details
- **Optimizer**: Adam
- **Loss**: Categorical Cross-Entropy
- **Class Weights**: Inverse frequency (handles imbalance)
- **EarlyStopping**: patience=20, monitoring val_loss
- **ReduceLROnPlateau**: patience=7, factor=0.5
- **Augmentation**: Rotation (±15°), flip, shift (10%), zoom (10%)

---

## 🔍 Explainability

**Grad-CAM** (Gradient-weighted Class Activation Mapping) visualizations confirm the models focus on clinically relevant anatomical regions:

| Grade | VGG-16 Confidence | Focus Area |
|-------|-------------------|------------|
| Grade 0 (Normal) | 60% | Broad joint space |
| Grade 2 (Mild) | 50% | Joint space narrowing |
| Grade 3 (Moderate) | 64% | Osteophyte regions |
| Grade 4 (Severe) | **93%** | Bone deformity + joint collapse |

---

## 📚 References

1. Deep learning based classification of tibio-femoral knee osteoarthritis
2. Efficient Deep Learning Approach for Arthritis Prediction
3. Deep learning to combat knee osteoarthritis and severity assessment
4. CNN-LSTM Framework for Knee Osteoarthritis Characterization
5. Comparative Analysis of Deep Learning Models for Early OA Detection
6. Deep Learning Analysis for Rheumatologic Imaging
7. AI for Imaging Evaluation in Rheumatology
8. Advancing Precision Rheumatology Using Machine Learning
9. Deep Learning Techniques for Orthopedic Disease Diagnosis
10. AI Turns X-rays into Time Machines for Arthritis Care

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | TensorFlow 2.x / Keras |
| GPU | NVIDIA Tesla P100 (16GB) |
| Platform | Kaggle Notebooks |
| Language | Python 3.10+ |
| Visualization | Matplotlib, Seaborn |
| Preprocessing | OpenCV (CLAHE) |

---

## 👤 Author

**Summer Research Project — 2026**

## 📄 License

This project is for academic/research purposes only.
