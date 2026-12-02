# Iris Recognition Papers — Methods, Datasets, Preprocessing & Results

Summary of the papers in `MD/` (duplicate `paper_w_e2555a9f… (1).md` omitted; same as the non-`(1)` file).

---

## Overview table

| # | Paper (file) | Year | Approach type | Main method | Datasets | Best reported result |
|---|---|---|---|---|---|---|
| 1 | [GJAI-2020-03-1105](#1-aiyieniko-et-al--feature-extraction-fusion) | 2020 | Classical features | 1D Log-Gabor + 2D Gabor fusion, Hamming | CASIA | Acc **97.22%** (fusion); ER **2.78%** |
| 2 | [1ba5d071](#2-shatat-et-al--vgg19--inceptionv3--irisnet) | 2022 | CNN + transfer learning | VGG-19 / Inception-V3 / IrisNet + SoftMax | UTIRIS-V1, CASIA-Iris-Twins-V3, CASIA-Iris-V3 Interval | VGG-19 **100%** (Interval & UTIRIS) |
| 3 | [21230dfd](#3-latif-et-al--cnn--vit-hybrid) | 2024 | Hybrid DL | CNN + Vision Transformer | CASIA Iris V1, MICHE, BMDB | Acc **93.66–93.88%** (BMDB) |
| 4 | [2b57877f](#4-sallam-et-al--custom-cnn) | — | End-to-end CNN | Custom CNN (+ fuzzy denoising) | CASIA-V1, ATVS | **98%** (CASIA-V1), **97.83%** (ATVS) |
| 5 | [5c205b2b](#5-liu-et-al--condensed-2-ch-cnn) | 2021 | Pairwise CNN + pruning | Condensed 2-channel CNN, radial attention | CASIA-V1 / V3-Interval / V4-Thousand | ID Acc **100% / 100% / 99.77%**; EER **0.33% / 0.76% / 1.19%** |
| 6 | [668aeac0](#6-tounsi-et-al--collarette--alexnet--svm) | 2022 | CNN features + SVM | AlexNet (FC7) + SVM on lower collarette | CASIA-Iris-Lamp V4 | Lower semicircle **100%** (10–20 classes), **94.17%** (40 classes) |
| 7 | [70117566](#7-alrikabi--inception-v1--resnet-101--svm) | 2026* | Feature fusion + SVM | Inception-v1 ⊕ ResNet-101 → SVM | CASIA-Iris-Interval 3.0, CASIA-Iris-Thousand 4.0, IITD | **96.50% / 97.63% / 98.42%** |
| 8 | [9ba004d3](#8-minaee--abdolrashidi--deepiris-resnet50) | — | End-to-end CNN | ResNet-50 fine-tuned | IIT Delhi | **95.5%** |
| 9 | [b5983c42](#9-farouk-et-al--canny--hough--cnn--hd) | 2022 | Hybrid classical + CNN | Canny + Hough; CNN or Hamming Distance | CASIA-Iris-Interval, IITD, MMU | CNN **98.01%** (MMU); HD **94.88%** (CASIA) |
| 10 | [c4ebfaa2](#10-azam--rana--cnn--svm) | 2020 | CNN features + SVM | Hough + rubber sheet + CNN + SVM | CASIA | **96.3%** |
| 11 | [d28af30f](#11-zambrano-et-al--low-level-cnn-layers) | 2022 | Off-the-shelf CNN features | Early CNN layers → binary codes; single match | CASIA Iris Lamp, CASIA Iris Thousand (+ dilation subset) | DenseNet-201 best; FRR @ FAR=0.1%; filter improves Acc ~**99%** |
| 12 | [e385b638](#12-nguyen-et-al--off-the-shelf-cnn--svm) | 2017 | Off-the-shelf CNN + SVM | AlexNet / VGG / Inception / ResNet / DenseNet + SVM | ND-CrossSensor-2013 (LG2200), CASIA-Iris-Thousand | DenseNet **98.7% / 98.8%** @ FAR=0.1% |
| 13 | [ff77de0d](#13-omran--alshemmary--irisnet) | 2020 | Custom CNN | IRISNet (Conv + SoftMax) | IITD V1 | SoftMax **96.43%** (normalized), **97.32%** (original) |
| 14 | [e2555a9f](#14-yin-et-al--survey-deep-learning-for-iris) | 2023 | Survey | Review of ~120 DL iris papers | Many (catalogued in survey) | N/A (survey) |
| 15 | [Li et al. 2019](#15-li-et-al--faster-r-cnn--gmm-iris-segmentation) | 2019 | Segmentation only | Faster R-CNN eye box + GMM pupil + MIGREP limbus | CASIA-Iris-Thousand | Both bounds **95.49%** (q ≥ 0.9); **0.06 s**/eye |

\*Journal year as printed on the paper.

---

## Datasets used across papers

| Dataset | Used by |
|---|---|
| CASIA (generic / V1) | 1, 3, 4, 5, 10 |
| CASIA-Iris-Interval / V3 Interval | 2, 5, 7, 9 |
| CASIA-Iris-Twins-V3 | 2 |
| CASIA-Iris-Thousand / V4 | 5, 7, 11, 12, 15 |
| CASIA-Iris-Lamp | 6, 11 |
| IIT Delhi (IITD) | 7, 8, 9, 13 |
| MMU | 9 |
| UTIRIS-V1 | 2 |
| ATVS | 4 |
| MICHE | 3 |
| BMDB (BioSecure) | 3 |
| ND-CrossSensor / LG2200 | 12 |

---

## Per-paper details

### 1. Aiyeniko et al. — Feature extraction fusion
**File:** `GJAI-2020-03-1105.md`

| | |
|---|---|
| **Methods** | 1D Log-Gabor, 2D Gabor, DCT, SIFT; feature-level fusion of 1D+2D Gabor (± DCT); Hamming distance matching |
| **Preprocessing** | Daugman integro-differential localization; rubber-sheet normalization to fixed rectangle |
| **Datasets** | CASIA iris images |
| **Results** | Combined 1D+2D Gabor: Acc **97.22%**, FRR **0.0186**, FAR **0.1052**, ER **2.78%** (abstract also cites 92.22% / ER 2.87%). 2D Gabor alone strong Acc; SIFT weakest FAR. Training time lowest for 1D Log-Gabor (~24.3 s) |

---

### 2. Shatat et al. — VGG19 / InceptionV3 / IrisNet
**File:** `paper_w_1ba5d071-5cca-482b-bc53-eac059114554.md`

| | |
|---|---|
| **Methods** | Transfer learning: VGG-19, Inception-V3, IrisNet; SoftMax classification |
| **Preprocessing** | Quality enhancement; Hough transform + integro-differential segmentation; Cartesian→polar; resize to **150×300** |
| **Datasets** | UTIRIS-V1, CASIA Iris Twins-V3, CASIA-Iris-V3 Interval |
| **Results** | VGG-19 best: Interval Acc/P/R **1.0**, Twins **0.98/0.99/0.98**, UTIRIS **1.0**; recognition **&lt; 1 s**/person |

---

### 3. Latif et al. — CNN + ViT hybrid
**File:** `paper_w_21230dfd-0fb7-48de-9c15-532d42f465b9.md`

| | |
|---|---|
| **Methods** | Hybrid CNN + Vision Transformer; cross-entropy loss; learning-rate study (0.0001 vs 0.001) |
| **Preprocessing** | Crop/resize to **128×128**; dataset split 50/25/25 train/val/test; BMDB uses provided crop parameters |
| **Datasets** | CASIA Iris V1 (756 imgs), MICHE (~3732), BMDB (~1600) |
| **Results** | Acc up to **93.66%** (abstract); **93.88%** with 50 epochs, LR **0.0001** on BMDB. Test time/image: BMDB **0.12 s**, MICHE **0.16 s**, CASIA **0.19 s** |

---

### 4. Sallam et al. — Custom CNN
**File:** `paper_w_2b57877f-647d-4c46-b32f-05b32d9c9996.md`

| | |
|---|---|
| **Methods** | Custom CNN (conv + max-pool + FC + SoftMax); categorical cross-entropy |
| **Preprocessing** | Detection/localization; fuzzy denoising; two segmentation modes (side strips vs full iris crop); input **400×400** grayscale |
| **Datasets** | CASIA-V1, ATVS |
| **Results** | CASIA-V1 Acc **98%**; ATVS Acc **97.83%** |

---

### 5. Liu et al. — Condensed 2-ch CNN
**File:** `paper_w_5c205b2b-6048-4ad9-8a95-1ed61f650edb.md`

| | |
|---|---|
| **Methods** | Multi-branch then pruned 2-channel CNN; radial attention; online augmentation (brightness, rotation, radial); optional fine-tune; encoding for large galleries |
| **Preprocessing** | OSIRIS v4.1 segmentation & normalization; crop borders; resize **30×360**; histogram equalization |
| **Datasets** | CASIA-V1, CASIA-V3-Interval, CASIA-V4-Thousand |
| **Results** | Identification Acc **100% / 100% / 99.77%**; Verification EER **0.33% / 0.76% / 1.19%**. Cross-DB EER ~**3.54%** on V4 without fine-tune. ~0.25 ms/pair on GPU |

---

### 6. Tounsi et al. — Collarette + AlexNet + SVM
**File:** `paper_w_668aeac0-75e4-49ce-9379-5491ddae0608.md`

| | |
|---|---|
| **Methods** | AlexNet FC7 features + multiclass SVM; focus on zigzag collarette (full vs lower semicircle) |
| **Preprocessing** | Denoising; Canny + circular Hough for collarette; Daugman rubber sheet; CLAHE; resize **227×227**; gray→RGB; 70/30 split |
| **Datasets** | CASIA-Iris-Lamp V4 (up to 400 images / 40 classes) |
| **Results** | Lower semicircle Acc: **100%** (100–200 imgs), **94.17%** (400 imgs) vs full circle **93.33% / 91.67% / 88.33%** |

---

### 7. Alrikabi — Inception-v1 + ResNet-101 + SVM
**File:** `paper_w_70117566-713c-4ada-a2bd-33ad6eaa6165.md`

| | |
|---|---|
| **Methods** | Features from Inception-v1 and ResNet-101 concatenated; SVM classifier |
| **Preprocessing** | Iris segmentation + normalization before CNN feature extraction |
| **Datasets** | CASIA-Iris-Interval (3.0), CASIA-Iris-Thousand (4.0), IITD Delhi |
| **Results** | Fusion Acc **96.50% / 97.63% / 98.42%** (beats single-network baselines on all three) |

---

### 8. Minaee & Abdolrashidi — DeepIris (ResNet50)
**File:** `paper_w_9ba004d3-1022-4771-b905-bfb1a5552a7f.md`

| | |
|---|---|
| **Methods** | End-to-end ResNet-50; last layer adapted to #classes; visualization of important iris regions |
| **Preprocessing** | Resize to **224×224**; few-shot style split (4 test images/person); Adam, LR 0.0002, 100 epochs |
| **Datasets** | IIT Delhi (2240 images, 224 subjects, 320×240) |
| **Results** | Acc **95.5%** (vs multiscale morphologic baseline **87.94%**) |

---

### 9. Farouk et al. — Canny + Hough + CNN / HD
**File:** `paper_w_b5983c42-155d-4343-936f-ef452e2e0383.md`

| | |
|---|---|
| **Methods** | Canny edge detection + Hough segmentation; then CNN classifier **or** Hamming Distance on templates |
| **Preprocessing** | Edge detection + circular Hough segmentation (critical for HD) |
| **Datasets** | CASIA-Iris-Interval, IITD, MMU |
| **Results** | CNN: CASIA **91.56%**, IITD **96.56%**, MMU **98.01%**. HD: CASIA **94.88%** (best HD), MMU HD **94.96%** |

---

### 10. Azam & Rana — CNN + SVM
**File:** `paper_w_c4ebfaa2-990c-4759-95a5-b9b06ea8e6a1.md`

| | |
|---|---|
| **Methods** | CNN feature extraction + SVM classification |
| **Preprocessing** | Circular Hough segmentation; Daugman rubber-sheet normalization |
| **Datasets** | CASIA (100 images / 100 subjects in reported experiment) |
| **Results** | Acc **96.3%** (vs Gabor 92.85%, PCA 94%, PCA+DWT 95.4%) |

---

### 11. Zambrano et al. — Low-level CNN layers, single matching
**File:** `paper_w_d28af30f-c1f8-4cca-8bb7-b24ef830384c.md`

| | |
|---|---|
| **Methods** | Features from early layers of DenseNet / Inception / Inception-ResNet / NASNet / ResNet / Xception; mask-aware feature filtering; binarization; **no bit-shifting**, single match; no fine-tuning |
| **Preprocessing** | Segmentation (Wang et al.); rubber sheet; gray→RGB; mask + contrast enhancement; feature z-score + λ selection |
| **Datasets** | CASIA Iris Lamp, CASIA Iris Thousand (+ significant-dilation subsets) |
| **Results** | DenseNet-201 most accurate; filtering cuts errors (**~13%** fewer FP+FN) and Acc ~**99.08%** (Thousand, FAR=0.1%); feature-extract time cut up to **~59%** vs full net |

---

### 12. Nguyen et al. — Off-the-shelf CNN + SVM
**File:** `paper_w_e385b638-d2ec-45d4-8e19-503b4e95f37c.md`

| | |
|---|---|
| **Methods** | Frozen ImageNet CNNs (AlexNet, VGG, Inception, ResNet, DenseNet); layer-wise features → multiclass SVM |
| **Preprocessing** | Two-circle segmentation; rubber-sheet / polar normalization |
| **Datasets** | ND-CrossSensor-2013 (LG2200), CASIA-Iris-Thousand; 70/30 train/test per class |
| **Results** | DenseNet peak **98.7%** (LG2200), **98.8%** (CASIA-Thousand) @ FAR=0.1%. IrisCode baseline ~**91%**. ResNet/Inception ~**98%+**; VGG ~**93%** |

---

### 13. Omran & AlShemmary — IRISNet
**File:** `paper_w_ff77de0d-6c7e-49aa-922a-e46603b20a0d.md`

| | |
|---|---|
| **Methods** | IRISNet: 4 conv + ReLU + pooling + FC + SoftMax; Adam + backprop. Also compared to AlexNet / VGG-16 |
| **Preprocessing** | Enhancement; Canny + CHT segmentation; Cartesian→polar normalization |
| **Datasets** | IITD V1 |
| **Results** | SoftMax Acc **0.9643** (normalized) / **0.9732** (original/unsegmented exp). Beats SVM/KNN/DT/NB. IRISNet **96.43%** vs AlexNet **95.09%**, VGG-16 **94.42%**. Recognition &lt; 1 s/person |

---

### 14. Yin et al. — Survey: Deep Learning for Iris Recognition
**File:** `paper_w_e2555a9f-e59b-42cf-9907-966ee6f9db4c.md`

| | |
|---|---|
| **Type** | Survey (~120 papers), not a new system |
| **Coverage** | Datasets catalog; DL for identification, segmentation, presentation-attack detection, localization; challenges & future work |
| **Keywords** | Iris recognition, iris datasets, deep learning, CNNs |

---

### 15. Li et al. — Faster R-CNN + GMM iris segmentation
**File:** `An_Efficient_and_Robust_Iris_Segmentation_Algorith.md`

| | |
|---|---|
| **Methods** | Shallow Faster R-CNN (chosen Model I: 5×5 conv then three 3×3 convs, 64 filters, input **120×160**, RoI 32×32, FC 128→2) finds the eye. GMM on a 9-D pixel vector (normalized coords, 5×5 median, eight 5×13 Gabor filters; σ=2, λ=5) fits the pupil inside that box. Pupil circle from five scan points. Limbus from enhanced MIGREP: ray lengths s1/s2 scale with the box, then a local-gradient point is kept only if its radius is within ε=2 of a reference radius |
| **Preprocessing** | Grayscale. Detection runs on a downscaled image and the box is mapped back. GMM mask is cleaned by 8-connected grouping (>250 px, axis ratio <1.15), hole fill, and a 4×4 morphological opening. No rubber-sheet normalization and no identity matching in the experiments |
| **Datasets** | CASIA-Iris-Thousand (1,000 subjects, 20,000 NIR images, IKEMB-100; many with glasses and specular reflection). Train 6,000 left + 6,000 right; test 4,000 + 4,000. Iris and pupil circles were labeled by hand |
| **Results** | Segmentation score is the fraction of images with q ≥ **0.9**, where q is the mean radial intensity gap between a circle dilated and eroded by d (pupil d=10, limbus d=15, N=36 samples). A pass is meant to imply ≥ **0.5 IoU** with the label. Pupil **96.77%**, limbus **98.32%**, both **95.49%**, against **51.60% / 70.17% / 47.84%** for their earlier fixed-parameter MIGREP. Eye detector precision/recall **0.9778 / 0.9805** at IoU 0.8 (larger models C/D are ~0.99 but ~0.3 s). Full segmentation ~**0.06 s**/eye (MATLAB, 3.4 GHz + GTX 1080), about 1.87× faster than the VGG-16 segmenter in He et al. (0.112 s). GMM training ~5 min; an SVM pupil model took >3 days and fit worse |

---

## Method families (quick map)

```
Classical handcrafted
  └─ Gabor / Log-Gabor / DCT / SIFT + Hamming     → Paper 1

Classical pipeline + shallow ML
  └─ Hough + rubber sheet + CNN/SVM or HD         → Papers 9, 10, 13 (preproc)

ROI specialization
  └─ Zigzag collarette + AlexNet + SVM            → Paper 6

End-to-end / transfer CNNs
  ├─ Custom CNN                                   → Papers 4, 13
  ├─ ResNet-50 fine-tune                          → Paper 8
  ├─ VGG / Inception / IrisNet transfer           → Paper 2
  └─ Condensed 2-ch CNN + pruning                 → Paper 5

CNN feature extractors (frozen) + classifier
  ├─ Off-the-shelf mid/late layers + SVM          → Paper 12
  ├─ Early layers → binary codes (no shift)       → Paper 11
  └─ Dual-CNN feature concat + SVM                → Paper 7

Hybrid attention architectures
  └─ CNN + Vision Transformer                     → Paper 3

Survey / taxonomy
  └─ Deep learning for IR review                  → Paper 14

Iris segmentation (not a full recognizer)
  └─ Faster R-CNN eye box + GMM pupil + MIGREP    → Paper 15
```

---

## Common preprocessing stack

Most recognition papers share a Daugman-style pipeline, with variations:

1. **Acquisition** — near-IR or visible (UTIRIS) eye images  
2. **Enhancement** — median blur, CLAHE / histogram EQ, contrast stretch  
3. **Segmentation** — integro-differential operator, Circular Hough (+ Canny), OSIRIS, or learned masks. Paper 15 is a segmenter: Faster R-CNN eye box, GMM pupil, radial-gradient limbus. It stops at the two circles  
4. **Normalization** — rubber-sheet / polar unwrap to fixed size (e.g. 20×240, 30×360, 150×300). Paper 15 does not do this step  
5. **Optional** — eyelid/eyelash masking, collarette crop, gray→RGB for pretrained CNNs, resize to network input (224 / 227 / 128)

Papers that **skip or lighten** classical segmentation: end-to-end nets (8, parts of 3/4), and some transfer setups that feed whole or lightly cropped eyes.

---

## Notes

- Metrics are **not always comparable** (closed-set Acc vs Acc @ FAR=0.1% vs EER vs FRR/FAR). Prefer same-dataset, same-protocol comparisons.
- Paper 15’s **95.49%** is a segmentation rate (both circles pass q ≥ 0.9), not an identification accuracy. Do not line it up with the recognition numbers above.
- Reported near-100% Acc often uses small class counts or favorable splits; treat with care for large-gallery ID.
- Source PDFs live in `pdf/`; MD text for several files still contains OCR artifacts.
