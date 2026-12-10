# Colonoscopy Polyp Detection and Histological Classification

**Technical Project Report**

## 1. Executive Summary

This project develops and evaluates a two-stage computer vision pipeline for colonoscopy images: a **histological classifier** (adenoma vs. hyperplastic) and a **lesion detector** (polyp localization), combined into an end-to-end system.

| Task | Model | Primary Result | 
| ----- | ----- | ----- | 
| **Stage 1: Polyp Classification** | EfficientNet-B0 (35 epochs, 5-fold OOF) | **0.71** *(honest, leak-free ceiling)* | 
| **Stage 2: Lesion Detection** | YOLOv8n (40 epochs, 5-fold) | **mAP@50: 0.9364** *(Det. Rate: 0.9078)* | 
| **End-to-End Pipeline** | YOLO box $\rightarrow$ crop $\rightarrow$ E6 classifier | **0.6775** *(pre-selected* $1.35\times$*)* / **0.7073** *(post-hoc* $1.05\times$*)* | 

**Core Finding:** Histological classification on this dataset is **data-limited, not model-limited**. A 5M-parameter CNN easily memorizes the training set (train accuracy $1.0000$, out-of-fold accuracy $\approx 0.71$), and switching to a stronger self-supervised representation (frozen DINOv2 ViT-S/14) does not improve performance ($0.6961$). In contrast, polyp localization on the exact same dataset and patient splits is largely solved ($\text{mAP@50} = 0.9364$). In short: the system reliably knows **where** the polyp is, and predicts **what type** it is with $\approx 70\%$ accuracy.

## 2. Dataset & Controlled Experimental Setup

### 2.1 Dataset Specifications & Biological Framing

* **Source Images:** 798 colonoscopy images ($512 \times 512$ pixels, 100% uniform resolution)

* **Annotations / Lesions:** 803 manually drawn lesion polygons (798 annotation files; 5 multi-lesion images)

* **Unique Patients:** 403 patients

* **Lesion Size Distribution (in** $512 \times 512$ **source):** Median longest side $= 117.0\text{ px}$ (mean $134.5\text{ px}$, min $28.0\text{ px}$, max $460.0\text{ px}$); median area $= 10,300\text{ px}^2$

* **Histopathological Labels (3-class):** `tubular` ($n = 260$), `hyperplastic` ($n = 271$), `tubulovillous` ($n = 272$)

* **Binary Target:** `hyperplastic` ($n = 271$, $33.7\%$) vs. `adenoma` (`tubular` + `tubulovillous`, $n = 532$, $66.3\%$)

**Why Binary/Hierarchical Instead of Ordinal:** The three classes do not lie on a single linear axis. Biologically, they form a two-branch tree: hyperplastic polyps arise from the *serrated pathway*, whereas tubular and tubulovillous adenomas belong to the *conventional adenoma-carcinoma pathway*. Continuity exists only within adenomas (villous component increases with growth). Because of this, ordinal loss was rejected in favor of binary adenoma vs. hyperplastic classification.

### 2.2 Leakage Control & Evaluation Protocol

To prevent patient-level data leakage (images of the same patient appearing in both training and validation), the dataset was split using **5-fold `StratifiedGroupKFold`** grouped by patient ID (`random_state=42`). The exact same `folds.csv` split was used across all eight experiments (E1–E8).

All reported classification metrics are **Out-of-Fold (OOF)** scores computed by pooling validation predictions across all 803 lesions rather than averaging fold accuracies. No separate internal validation split was carved out from training folds, as reducing the 803-sample training pool further weakens the classifier.

### 2.3 Controlled Variables (Baseline Classification Setup: E1–E4, E6)

* **Hardware:** NVIDIA T4 GPU (Google Colab)

* **Backbone:** ImageNet-pretrained `EfficientNet-B0` ($\approx 5\text{M}$ parameters)

* **Input Resolution:** $320 \times 320$ pixels (Validation: Resize $364 \rightarrow \text{CenterCrop } 320$)

* **Training Schedule:** 35 fixed epochs (no early stopping), batch size $= 32$

* **Optimizer & Loss:** `AdamW` ($\text{lr} = 3 \times 10^{-4}$, $\text{weight\_decay} = 10^{-4}$), `CosineAnnealingLR` ($T_{\max} = 35$), `CrossEntropyLoss` ($\text{label\_smoothing} = 0.1$)

* **Training Augmentation:** `RandomResizedCrop(320, scale=(0.65, 1.0), ratio=(0.85, 1.18))`, `RandomHorizontalFlip`, `RandomVerticalFlip(p=0.2)`, `ColorJitter(0.25, 0.25, 0.2, 0.03)`, `GaussianBlur(kernel=3, p=0.15)`, ImageNet normalization

* **Test-Time Augmentation (TTA):** Average predicted probabilities of original and horizontally flipped images

## 3. Experimental Summary Matrix (E1–E8)

| Exp. | Independent Variable (What Changed?) | Primary Evaluation Metrics | Train Acc. / Gen. Gap | 
| ----- | ----- | ----- | ----- | 
| **E1** | **3-class baseline:** `tubular` / `hyperplastic` / `tubulovillous`, $2.5\times$ bbox crop, image only | OOF Acc: **0.5380**, macro-F1: **0.5360**, Derived Binary Acc: **0.6949** | 1.0000 *(ens.)* / 0.4620 | 
| **E2** | **Binary target:** Collapsed into `hyperplastic` ($0$) vs. `adenoma` ($1$) | OOF Acc: **0.6999**, macro-F1: **0.6497**, ROC-AUC: **0.7291**, Sens: **0.8139**, Spec: **0.4760** | 0.9988 / 0.2989 | 
| **E3** | **Epoch curve logging:** Evaluated at epochs $\{5, 10, 15, 20, 25, 30, 35\}$ (unseeded) | Ep. 35 OOF Acc: **0.7173** *(Peak Ep. 25: **0.7235**)*, macro-F1: **0.6615**, ROC-AUC: **0.7183** | 0.9991 / 0.2818 | 
| **E4** | **Metadata fusion + deterministic seed:** Added scaled `crop_side` $\in [0, 1]$ to classifier head (`Linear(1281, 2)`), `SEED = 42 + k` | OOF Acc: **0.7447**, macro-F1: **0.7007**, ROC-AUC: **0.7726**, Sens: **0.8515**, Spec: **0.5351** *(Shuffled `crop_side`: 0.7447)* | 1.0000 / 0.2553 | 
| **E5** | **Frozen ViT backbone:** `vit_small_patch14_dinov2.lvd142m` ($448 \times 448$, 384-d features) + `StandardScaler` + `LogisticRegression(C=0.1)` | OOF Acc: **0.6961** *(Best sweep `C=0.01`: **0.7210**, AUC: **0.7546**)*, macro-F1: **0.6544**, ROC-AUC: **0.7325** | 0.9364 / 0.2403 | 
| **E6** | **Tight masked crop:** Polygon-area crop ($\text{side} = \sqrt{\text{area}/0.45}$, median $131\text{ px}$) with black background outside mask (`SEED = 42 + k`) | OOF Acc: **0.7086**, macro-F1: **0.6666**, ROC-AUC: **0.7499**, Sens: **0.8026**, Spec: **0.5240** | 0.9946 / 0.2860 | 
| **E7** | **Stage 2 — Lesion Detection:** `YOLOv8n` ($640 \times 640$, 40 epochs, batch 16, 1 class `polyp`, same patient folds) | mAP@50: **0.9364**, mAP@50-95: **0.7305**, Precision: **0.9264**, Recall: **0.8820**, Det. Rate ($\text{IoU} \ge 0.5$): **0.9078** *(Center baseline: 0.0112)* | — | 
| **E8** | **End-to-End Pipeline:** E7 detected box $\rightarrow$ square crop ($1.35\times$ pre-selected; $1.05\times$ sweep) $\rightarrow$ E6 classifier (no retraining) | Detected ($n=729$): **0.7462** ($1.35\times$) / **0.7791** ($1.05\times$); **End-to-End (**$n=803$**):** **0.6775** ($1.35\times$) / **0.7073** ($1.05\times$) | — | 

**Reference Baselines (No ML Model,** $n = 803$**):**

* Always predict `adenoma`: **0.6625** ($532 / 803$)

* Single metadata threshold (`crop_side >= 243` $\rightarrow$ `adenoma`): **0.7098**

## 4. Diagnostic Progression & Key Findings

### 4.1 Stage 1: Diagnosing the Classification Ceiling (E1–E6)

Rather than tuning hyperparameters blindly, E1 through E6 were designed as a sequence of diagnostic tests to isolate why validation accuracy stalled around $\approx 0.71$.

* **E1 (3-Class Baseline & Overfitting Discovery):** Direct 3-class training yielded an OOF accuracy of $0.5380$ (derived binary accuracy $0.6949$), while the 5-model ensemble evaluated on the full set reached $1.0000$. This $0.46$ gap confirmed severe memorization.

* **E2 (Binary Simplification):** Collapsing the target to the primary clinical question (`adenoma` vs. `hyperplastic`) did not break the ceiling ($0.6999$ OOF vs. $0.9988$ train; gap $0.2989$). The bottleneck was not class-boundary ambiguity between tubular and tubulovillous subtypes.

* **E3 (Epoch Curve Analysis):** Evaluating at 7 checkpoints (epochs 5 to 35) showed that training accuracy already hits $0.9490$ by epoch 5 and $0.9911$ by epoch 15, while OOF accuracy rises from $0.6687$ to a plateau around $0.7173$ (peak $0.7235$ at epoch 25). Because the generalization gap remains constant ($\approx 0.28$) from epoch 5 onward, reducing epochs only hurts accuracy.

* **E4 (Metadata Fusion & Measurement Noise):** Adding scaled `crop_side` to the classifier head and fixing `SEED = 42 + k` produced the highest raw OOF accuracy ($0.7447$, ROC-AUC $0.7726$). However, **this number should not be treated as a deployable gain**:

  1. In a permutation test where `crop_side` was shuffled at inference time, accuracy dropped by $0.0000$ ($0.7447 \rightarrow 0.7447$). The model assigned near-zero weight to the scalar input.

  2. Comparing identical unseeded runs (E2 vs. E3) already showed a $1.74$-point variance. Thus, the jump to $0.7447$ reflects seed/optimization variance rather than metadata fusion.

  3. Clinically, `crop_side` confounds true lesion size with camera distance and endoscopist framing, making it unreliable at inference.

* **E5 (Frozen DINOv2 — Testing the Representation Hypothesis):** To test whether ImageNet-pretrained CNN features were missing fine surface texture (pit patterns), we extracted frozen features from `DINOv2 ViT-S/14` ($22\text{M}$ parameters, self-supervised on 142M images) at $448 \times 448$ resolution. With $14 \times 14$ patches, a median lesion spans $\approx 7 \times 7$ ViT patches compared to $\approx 2$ final spatial cells in the CNN—roughly $25\times$ finer spatial granularity. A deterministic `LogisticRegression` head (`C=0.1`) scored $0.6961$ (best regularization sweep `C=0.01`: $0.7210$, AUC $0.7546$). Notably, even a 384-weight linear head memorized all 803 samples once regularization was relaxed (`C >= 1.0` $\rightarrow$ train acc $1.0000$, OOF $0.6750$). Capacity and representation were not the bottleneck.

* **E6 (Removing the Size Shortcut):** Because a single threshold on `crop_side` alone achieves $0.7098$, E6 neutralized scale cues by cropping tightly to polygon area ($\text{lesion} \approx 45\%$ of square) and masking everything outside the polygon to black. OOF accuracy settled at $0.7086$ (ROC-AUC $0.7499$). Stratifying E6 predictions by lesion size confirmed the shortcut:

  * Small ($n=275$): accuracy $0.6545$ (majority baseline $0.585$)

  * Medium ($n=261$): accuracy $0.6360$ (majority baseline $0.682$)

  * Large ($n=267$): accuracy $0.8352$ (majority baseline $0.899$)

  In the medium and large bins, the model underperformed a constant majority-class guess, showing that much of the apparent accuracy stems from size-prevalence correlation rather than fine-grained texture discrimination.

### 4.2 Stage 2: Lesion Detection (E7)

Using the exact same 5 patient-level folds, `YOLOv8n` ($3\text{M}$ parameters, COCO-pretrained, $640 \times 640$ input, 40 epochs) achieved strong localization performance:

* **mAP@50:** $0.9364 \pm 0.0157$

* **mAP@50-95:** $0.7305 \pm 0.0354$

* **Precision / Recall:** $0.9264$ / $0.8820$

* **Detection Rate (**$\text{IoU} \ge 0.5$**):** $0.9078 \pm 0.0194$

To verify this was not a trivial center-bias artifact, we evaluated an untrained center-box baseline (placing a median-sized box at the image center): it achieved a detection rate of only $0.0112$ (only 10/803 lesions are centered; median normalized distance from center is $0.170$).

### 4.3 End-to-End Pipeline Integration (E8)

In E8, fold $k$'s YOLO detector generates bounding boxes on fold $k$'s validation images, which are square-cropped and passed directly to fold $k$'s E6 classifier (zero retraining, zero leakage). Unmatched lesions ($74 / 803$) are counted as errors in the end-to-end score.

| Evaluation Setting | Accuracy | 
| ----- | ----- | 
| E6 with manual polygon mask (reference, $n=803$) | $0.7086$ | 
| E6 with manual GT bounding box ($n=803$) | $0.7223$ | 
| YOLO box $\rightarrow$ E6 on detected lesions ($n=729$, $1.35\times$ crop) | $0.7462$ | 
| **End-to-End (**$n=803$**, missed = wrong, pre-selected** $1.35\times$**)** | $0.6775$ | 
| **End-to-End (**$n=803$**, post-hoc** $1.05\times$ **tight crop)** | $0.7073$ | 
| Constant "always adenoma" baseline (end-to-end) | $0.6189$ | 

**Key Pipeline Observations & Nuances:**

1. **Box Crop Outperforms Mask Crop (**$0.7223$ **vs.** $0.7086$**):** Keeping real surrounding mucosal tissue outside the lesion boundary helps the classifier. Because of this, a planned Stage 3 masking step using MedSAM to black out the background (**E9**) was intentionally cancelled.

2. **Tighter Cropping (**$1.05\times$**) Improves Separation:** Tightening the YOLO crop multiplier from $1.35\times$ to $1.05\times$ increased end-to-end accuracy to $0.7073$ and widened the mean predicted probability gap between adenomas and hyperplastic polyps (from $+0.193$ at $1.60\times$ to $+0.349$ at $1.05\times$), boosting hyperplastic specificity from $0.306$ to $0.517$. Note that because E6 was trained on black-masked crops, wider unmasked crops ($1.60\times$) also introduce out-of-distribution background tissue; tightening to $1.05\times$ reduces this domain shift. Since $1.05\times$ was selected post-hoc, $0.6775$ **(**$1.35\times$**)** remains the primary pre-selected end-to-end metric.

3. **Detection Selection Bias:** On the 729 detected lesions, YOLO found $93.4\%$ of adenomas ($497/532$) but only $85.6\%$ of hyperplastic polyps ($232/271$). Because harder, smaller hyperplastic lesions are disproportionately missed, the accuracy on the detected subset ($0.7462$) benefits slightly from easier case selection, while the $9.2\%$ missed-lesion penalty ($-0.0688$) remains the single largest drop in end-to-end performance.

## 5. Limitations & Discarded Approaches

### Limitations

* **Pre-cropped Source Images:** The 798 images are $512 \times 512$ frames already cropped around the lesion region. In raw full-frame colonoscopy video, polyps appear smaller and near frame edges; the $0.9364$ mAP@50 will not transfer directly without full-frame training data.

* **Sample Size & Fold Variance:** With 403 patients ($\approx 160$ validation lesions per fold), misclassifying a single patient shifts fold accuracy noticeably, and repeat CNN runs vary by $\approx 1.7\text{--}2.7$ percentage points.

* **Missed Lesions (Recall** $= 0.8820$**):** $11.8\%$ of lesions are not detected at $\text{IoU} \ge 0.5$. Clinically, recall is more critical than mAP.

* **Confounded Scale (`crop_side`):** True physical polyp size cannot be separated from camera-to-mucosa distance in standard monocular white-light frames.

* **Single Center / Single Device:** No external validation cohort was available.

### Intentionally Discarded Approaches

* **Higher Input Resolution (**$448 \times 448$ **for CNN):** Source images are $512 \times 512$ with a median lesion size of $117\text{ px}$; upsampling adds no new visual information.

* **Ordinal Loss:** Biologically misaligned with the two-pathway polyp taxonomy.

* **CutMix & CLAHE:** Deprioritized once E3 and E5 showed that the ceiling was driven by data/information limits rather than simple training regularization.

* **E9 (MedSAM Background Masking):** Cancelled after E8 showed unmasked bounding-box crops outperformed black-masked crops ($0.7223$ vs. $0.7086$).

## 6. Recommendations for Next Steps

1. **Data Collection Over Model Scaling:** Further architecture changes or longer training are unlikely to move the $\approx 0.71$ ceiling on this dataset. The highest-leverage next steps are multi-center data, multi-distance captures of the same lesion (to decouple size from zoom), and full-frame uncropped video frames for detection.

2. **MedSAM for Visualization, Not Masking:** While masking out the background hurts classification, MedSAM remains the right tool if the clinical interface needs clean polyp boundary overlays (`YOLO -> MedSAM -> UI`).

3. **Clinical Operating Threshold:** Lowering the classification threshold (e.g., from $0.50$ to $0.30\text{--}0.40$) pushes adenoma sensitivity above $0.90\text{--}0.95$ at the cost of hyperplastic specificity ($\approx 0.26\text{--}0.38$). Threshold selection should be driven by clinical risk tolerance rather than raw accuracy.