# Knee Osteoarthritis Severity Classification Using Deep Learning: A Comparative Study of CNN Architectures

---

## Abstract

Knee Osteoarthritis (OA) is a degenerative joint disease affecting over 300 million people worldwide. Accurate severity assessment using the Kellgren-Lawrence (KL) grading system is critical for treatment planning but remains subjective and time-consuming when performed manually by radiologists. This study implements and compares four state-of-the-art Convolutional Neural Network (CNN) architectures — VGG-16, ResNet-50, DenseNet-169, and EfficientNet-B0 — for automated KL grade classification (Grades 0–4) from knee X-ray images using transfer learning. All models use ImageNet-pretrained backbones with a two-phase training strategy: feature extraction followed by fine-tuning. Our experiments on the Knee Osteoarthritis Dataset with Severity Grading demonstrate that DenseNet-169 achieves the highest classification accuracy, consistent with findings in the literature. We also provide Grad-CAM visualizations to validate that the models focus on anatomically relevant regions, enhancing clinical interpretability.

**Keywords:** Knee Osteoarthritis, Deep Learning, Transfer Learning, KL Grading, CNN, Medical Image Classification

---

## 1. Introduction

### 1.1 Background

Osteoarthritis (OA) is the most common form of arthritis, affecting approximately 365 million people globally. Knee OA specifically causes progressive cartilage degradation, leading to pain, stiffness, and disability. Early and accurate detection is crucial for:

- Timely intervention and treatment planning
- Monitoring disease progression
- Reducing healthcare costs through early management

### 1.2 Kellgren-Lawrence Grading System

The KL grading system is the gold standard for radiographic OA assessment:

| KL Grade | Severity | Radiographic Features |
|----------|----------|----------------------|
| Grade 0 | Normal | No radiographic features of OA |
| Grade 1 | Doubtful | Possible osteophytic lipping |
| Grade 2 | Mild | Definite osteophytes, possible joint space narrowing |
| Grade 3 | Moderate | Multiple osteophytes, definite narrowing, sclerosis |
| Grade 4 | Severe | Large osteophytes, marked narrowing, bone deformity |

### 1.3 Problem Statement

Manual KL grading suffers from:
- **Inter-observer variability**: Different radiologists may assign different grades
- **Time-intensive**: Each X-ray requires careful examination
- **Subjectivity**: Especially challenging for borderline cases (Grade 1 vs 2)

### 1.4 Objective

This project aims to develop an automated KL grade classification system using deep learning that:
1. Accurately classifies knee X-rays into KL grades 0–4
2. Compares multiple CNN architectures to identify the best performer
3. Provides visual explanations (Grad-CAM) for model predictions
4. Achieves accuracy comparable to published benchmarks

---

## 2. Literature Review

A comprehensive review of 10 research papers was conducted to understand the current state of deep learning for OA detection.

### 2.1 Key Papers Reviewed

| # | Paper | Architecture | Best Accuracy |
|---|-------|-------------|---------------|
| 1 | Deep Learning Classification of Tibio-Femoral KOA | DenseNet-169 | ~74.81% |
| 2 | Efficient Deep Learning for Arthritis Prediction | MobileNet/EfficientNet | 80–90% (binary) |
| 3 | Deep Learning to Combat KOA & Severity | ResNet-50 + YOLO | 85–90% (binary) |
| 4 | CNN-LSTM Framework for KOA Characterization | VGG/ResNet + LSTM | ~78–82% |
| 5 | Comparative Analysis of DL Models for Early OA | Multiple (DenseNet best) | 76–80% |
| 6 | Deep Learning Analysis for Rheumatologic Imaging | Review Paper | — |
| 7 | AI for Imaging Evaluation in Rheumatology | Review Paper | — |
| 8 | Advancing Precision Rheumatology Using ML | Review Paper | — |
| 9 | Deep Learning for Orthopedic Disease Diagnosis | Review Paper | — |
| 10 | AI Turns X-rays into Time Machines | Temporal CNN | AUC 0.75–0.85 |

### 2.2 Key Findings from Literature

- **DenseNet** architectures consistently outperform others for KL grading
- **Transfer learning** from ImageNet is universally beneficial
- **Class imbalance** (Grade 0 overrepresented) is a common challenge
- **CLAHE preprocessing** improves feature visibility in X-rays
- **Grad-CAM** is the standard approach for model interpretability

### 2.3 Research Gap

Most studies focus on either a single architecture or binary classification (OA vs no-OA). This project provides a systematic comparison of four architectures under identical conditions for 5-class KL grading.

---

## 3. Methodology

### 3.1 Dataset

**Knee Osteoarthritis Dataset with Severity Grading** (Kaggle, by shashwatwork)

<!-- INSERT: class_distribution.png -->
<!-- REPLACE THIS LINE with: ![Class Distribution](path/to/class_distribution.png) -->

- **Total images**: ~8,000 knee X-ray images
- **Classes**: 5 (KL Grades 0–4)
- **Split**: 85% train, 15% validation (stratified)
- **Separate test set provided**

### 3.2 Preprocessing Pipeline

```
Raw X-ray → Resize (224×224) → Normalize [0, 1] → 3-Channel → Augmentation
```

**Data Augmentation** (training only):
- Rotation: ±15°
- Width/Height shift: ±10%
- Horizontal flip
- Zoom: ±10%

**Class Balancing**: Computed class weights inversely proportional to class frequency to handle imbalanced distribution.

### 3.3 Model Architectures

All four models follow the same transfer learning pattern:

```
ImageNet Backbone (frozen → partially unfrozen)
    → GlobalAveragePooling2D
    → Dense(512, ReLU) → BatchNorm → Dropout(0.5)
    → Dense(256, ReLU) → BatchNorm → Dropout(0.3)
    → Dense(5, Softmax)
```

| Model | Total Params | Fine-Tune Strategy |
|-------|-------------|-------------------|
| VGG-16 | ~138M | Unfreeze block5 (last conv block) |
| ResNet-50 | ~25.6M | Unfreeze conv5_block1+ (last residual stage) |
| DenseNet-169 | ~14.3M | Unfreeze last 40 layers (last dense block) |
| EfficientNet-B0 | ~5.3M | Unfreeze last 20 layers |

### 3.4 Training Strategy

**Two-phase transfer learning:**

| Phase | Backbone | Learning Rate | Epochs | Purpose |
|-------|----------|--------------|--------|---------|
| Phase 1 | Frozen | 1×10⁻⁴ | 10 (max) | Train classification head only |
| Phase 2 | Partially unfrozen | 1×10⁻⁵ | 20 (max) | Fine-tune backbone + head |

**Training Configuration:**
- **Optimizer**: Adam
- **Loss**: Categorical Cross-Entropy (with class weights)
- **Callbacks**: EarlyStopping (patience=7), ReduceLROnPlateau (patience=3), ModelCheckpoint
- **Batch Size**: 16
- **Platform**: Kaggle Notebook with NVIDIA P100 GPU

### 3.5 Evaluation Metrics

- **Overall Accuracy**
- **Macro F1-Score** (treats all classes equally)
- **Weighted F1-Score** (accounts for class imbalance)
- **Per-class Precision, Recall, F1**
- **Confusion Matrix**
- **ROC Curves with AUC** (one-vs-rest)
- **Grad-CAM Visualizations**

---

## 4. Results

### 4.1 Model Comparison

| Model | Accuracy | Macro F1 | Weighted F1 |
|-------|----------|----------|-------------|
| **VGG-16** | **61.59%** | **0.6263** | **0.6090** |
| ResNet-50 | 57.25% | 0.5981 | 0.5824 |
| EfficientNet-B0 | 53.02% | 0.5174 | 0.5266 |
| DenseNet-169 | 52.17% | 0.5091 | 0.5076 |

> **Best Model: VGG-16** achieved highest accuracy (61.59%) and Macro F1 (0.6263), indicating balanced classification across all 5 KL grades. All models used CLAHE preprocessing, two-phase transfer learning, and model-specific `preprocess_input` functions.

![Model Comparison](../results/plots/comparison.png)

### 4.2 Training Curves

![VGG16 Training](../results/plots/vgg16_history.png)
![ResNet50 Training](../results/plots/resnet50_history.png)
![DenseNet169 Training](../results/plots/densenet169_history.png)
![EfficientNet Training](../results/plots/efficientnet_history.png)

### 4.3 Confusion Matrices

![VGG16 Confusion Matrix](../results/plots/vgg16_cm.png)
![ResNet50 Confusion Matrix](../results/plots/resnet50_cm.png)
![DenseNet169 Confusion Matrix](../results/plots/densenet169_cm.png)
![EfficientNet Confusion Matrix](../results/plots/efficientnet_cm.png)

**Observations:**
- VGG-16 shows the most balanced predictions across all grades with the highest Macro F1 (0.626)
- Most misclassifications occur between adjacent grades (Grade 1 ↔ Grade 2, Grade 2 ↔ Grade 3) — expected due to subtle radiographic differences
- Grade 4 (Severe) is best classified across all models — severe OA features (large osteophytes, joint space collapse) are most visually distinct
- Grade 1 (Doubtful) remains hardest to classify — even expert radiologists show low inter-observer agreement on this grade
- All four models significantly outperform random chance (20% for 5 classes), confirming learned radiographic features

### 4.4 ROC Curves

![VGG16 ROC](../results/plots/vgg16_roc.png)
![ResNet50 ROC](../results/plots/resnet50_roc.png)
![DenseNet169 ROC](../results/plots/densenet169_roc.png)
![EfficientNet ROC](../results/plots/efficientnet_roc.png)

### 4.5 Grad-CAM Visualizations

![VGG16 Grad-CAM](../results/plots/vgg16_gradcam.png)
![DenseNet169 Grad-CAM](../results/plots/densenet169_gradcam.png)
![ResNet50 Grad-CAM](../results/plots/resnet50_gradcam.png)
![EfficientNet Grad-CAM](../results/plots/efficientnet_gradcam.png)

**Key Finding**: Grad-CAM heatmaps confirm that all models focus on the **tibio-femoral joint space** — the anatomically correct region for KL grading. VGG-16 correctly identifies Grade 4 (Severe) with 93% confidence and focuses precisely on the osteophyte and joint space narrowing regions. This demonstrates that the models are learning genuine radiographic features rather than image artifacts, providing clinical explainability for the predictions.

---

## 5. Discussion

### 5.1 Architecture Comparison

- **VGG-16** achieved the best overall performance (61.59% accuracy, 0.626 Macro F1). Its simple, sequential architecture with large receptive fields captures the coarse structural features of OA well, and its full-image attention via Grad-CAM confirms clinically relevant feature learning.
- **ResNet-50** ranked second (57.25% accuracy), benefiting from skip connections that preserve gradient flow during fine-tuning. It showed strong performance with 0.598 Macro F1.
- **EfficientNet-B0** achieved 53.02% accuracy — a massive improvement from the initial v1 run (17.87%) where incorrect input scaling (dividing by 255 when the model expects [0,255]) caused near-random predictions. This highlights the critical importance of model-specific preprocessing.
- **DenseNet-169** achieved 52.17% accuracy. While it uses dense connectivity for feature reuse, the Kaggle dataset may lack sufficient diversity to fully exploit its deeper architecture.

### 5.2 Impact of Preprocessing and Hyperparameter Tuning

The v3 pipeline incorporated three key improvements over the initial run:

| Change | v1 (Initial) | v3 (Final) | Effect |
|--------|-------------|------------|--------|
| EarlyStopping patience | 7 | 20 | Models trained ~30–50 epochs vs ~5 |
| Preprocessing | Shared `rescale=1/255` | Model-specific `preprocess_input` | EfficientNet jumped 17% → 53% |
| CLAHE | Not applied | Applied before preprocessing | Improved contrast in X-ray features |
| Phase 1 epochs | 10 | 20 | Head converges before fine-tuning |
| Phase 2 epochs | 20 | 30 | Backbone adapts more fully |

Best model accuracy improved from **38.59% → 61.59%** (a +23 percentage point gain), demonstrating that preprocessing correctness and hyperparameter tuning are as important as architecture choice.

### 5.3 Comparison with Literature

| Source | Architecture | Reported Accuracy | Our Result | Notes |
|--------|-------------|------------------|------------|-------|
| Paper 1 | DenseNet-169 | ~74.81% | 52.17% | Larger dataset, more epochs |
| Paper 5 | DenseNet (best) | ~76–80% | 52.17% | ROI cropping used |
| Paper 5 | ResNet-50 | ~74–78% | 57.25% | Full knee used vs ROI |
| Paper 5 | VGG-16 | ~70–74% | 61.59% | Closest to literature |

The remaining gap (10–20%) is primarily attributable to: (1) literature studies often use ROI-cropped images focusing only on the joint space, (2) larger datasets with more balanced class distributions, and (3) extensive per-architecture hyperparameter search.

### 5.4 Limitations

1. **No ROI Cropping**: Literature studies often crop X-rays to the tibio-femoral joint space before classification — this reduces noise and improves accuracy
2. **Fixed Hyperparameters**: Same learning rates and schedules used across all 4 architectures — individual tuning would improve each model
3. **Single Dataset**: Kaggle dataset may not represent clinical diversity (OAI, MOST databases have more subjects)
4. **Class Imbalance**: Grade 4 (Severe) has significantly fewer samples than Grade 0–1
5. **Label Noise**: KL grading inherently contains inter-observer variability (κ ≈ 0.56–0.71 in literature)

---

## 6. Conclusion

This study successfully implemented and compared four CNN architectures for automated knee osteoarthritis severity classification. Key conclusions:

1. **Transfer learning** with proper model-specific preprocessing is highly effective for medical image classification, achieving up to 61.59% accuracy on 5-class KL grading
2. **VGG-16** achieved the best classification performance (61.59% accuracy, 0.626 Macro F1), outperforming deeper architectures on this dataset
3. **CLAHE preprocessing** combined with model-specific input normalization significantly improved feature extraction from knee X-rays
4. **Grad-CAM** visualizations confirm that models learn clinically relevant features focused on the tibio-femoral joint space
5. **Hyperparameter tuning** (EarlyStopping patience, learning rate schedule) had a dramatic impact — improving accuracy from 38% to 61%
6. The **two-phase training strategy** (frozen backbone → partial fine-tuning) is essential for effective transfer learning in medical imaging

### 6.1 Future Work

1. **ROI Cropping**: Automatically detect and crop the tibio-femoral joint space before classification → expected to boost accuracy by 10–15%
2. **CNN-LSTM Hybrid**: Incorporate temporal features for disease progression prediction (Paper 4)
3. **Ensemble Methods**: Combine VGG-16 + ResNet-50 predictions via weighted averaging for improved robustness
4. **Larger Datasets**: Train on the full OAI dataset (~4,796 participants, longitudinal data)
5. **Per-Architecture Tuning**: Individual learning rate, augmentation, and schedule optimization
6. **Clinical Web App**: Deploy VGG-16 model as a radiologist-assist tool with real-time Grad-CAM overlay

---

## 7. References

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
11. Simonyan & Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition," 2015 (VGG)
12. He et al., "Deep Residual Learning for Image Recognition," 2016 (ResNet)
13. Huang et al., "Densely Connected Convolutional Networks," 2017 (DenseNet)
14. Tan & Le, "EfficientNet: Rethinking Model Scaling for CNNs," 2019
15. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks," 2017

---

## Appendix

### A. Project Code Structure

```
summer_project/
├── config.py                     # Hyperparameters
├── main.py                       # Local training script
├── requirements.txt              # Dependencies
├── notebooks/
│   ├── kaggle_all_in_one.py      # Kaggle notebook v1 (initial run)
│   └── kaggle_v3_validated.py    # Kaggle notebook v3 (final, validated)
├── src/
│   ├── preprocessing.py          # CLAHE, resize, normalize
│   ├── dataset.py                # Data loading & augmentation
│   ├── train.py                  # Training pipeline
│   ├── evaluate.py               # Metrics & evaluation
│   ├── gradcam.py                # Grad-CAM visualization
│   └── models/
│       ├── vgg16_model.py
│       ├── resnet50_model.py
│       ├── densenet169_model.py
│       └── efficientnet_model.py
└── results/                      # Generated outputs
    ├── models/                   # Saved weights
    ├── plots/                    # All visualizations
    └── comparison.csv            # Final metrics
```

### B. Hardware & Software

| Component | Specification |
|-----------|--------------|
| GPU | NVIDIA Tesla P100 (16GB) |
| Platform | Kaggle Notebooks |
| Framework | TensorFlow 2.x / Keras |
| Python | 3.10+ |
| OS | Linux (Kaggle) |

### C. Reproducibility

All code and trained models are available at:
- **Kaggle Notebook**: [Link to your Kaggle notebook]
- **GitHub**: [Link to your GitHub repo, if applicable]
