# DL_iris: iris recognition with deep learning

Closed-set iris recognition on five public iris datasets, compared across two approaches:

1. **Approach 1:** a frozen ImageNet CNN extracts features, and a separate machine-learning classifier (LDA, linear SVM, MLP, nearest template, …) identifies the eye.
2. **Approach 2:** an end-to-end network is trained or fine-tuned. It studies output activations (softmax, sigmoid, sparsemax, entmax, ArcFace), Bayesian output layers and pruning.

The identity unit is one eye (`subject-eye`): left and right eyes of a person are different classes. Results and analysis are in [rapport.md](rapport.md).

## Repository layout

| Path | Content |
|---|---|
| `Phase 1.ipynb` | Dataset import, inventory, class balance, photometry, I-SOCIAL-DB label checks |
| `approche1.ipynb` | Approach 1: preprocessing, backbone comparison, ablation, final test |
| `approche2.ipynb` | Approach 2: end-to-end networks, activation, Bayesian and pruning studies |
| `rapport.md` | Project report |
| `Dataset/` | Raw datasets (not tracked, see below) |
| `phase1_outputs/` | Image catalog and Phase 1 tables and figures |
| `approach1_outputs/`, `approach2_outputs/` | Splits, cached preprocessing and features, models, results |
| `pdf/`, `MD/` | Reference papers (PDF, plus Markdown extracts); `MD/iris_papers_methods_datasets_results.md` summarizes them |

## Data

The notebooks look for the following layout under `Dataset/`:

```
Dataset/
├── CASIA-Iris-Thousand/CASIA-Iris-Thousand/{subject}/{L|R}/*.jpg
├── CASIA-Iris-Interval/{subject}/{L|R}/*.jpg
├── iitd_Dataset/images/{subject}/*_{L|R}.bmp
├── MMU-Iris-Database/{subject}/{left|right}/*.bmp
├── I-SOCIAL-DB/I-SOCIAL-DB (online)/{ocular_images,binary_masks,circles}/
└── iris_thousands.csv
```

| Dataset | Images | Eye-classes | Role |
|---|---:|---:|---|
| CASIA-Iris-Thousand | 20,000 | 2,000 | primary recognition set |
| IITD | 2,240 | 435 | secondary recognition set |
| CASIA-Iris-Interval | 2,639 | 395 | unbalanced (1–26 images per eye) |
| MMU | 450 | 90 | sanity check |
| I-SOCIAL-DB | 3,286 | 800 | visible light; the only set with segmentation ground truth |

## Setup

Python 3.11 with:

```
numpy pandas matplotlib opencv-python pillow scikit-learn joblib torch torchvision
```

A CUDA GPU is strongly recommended. The results in the report were produced on an RTX 3060 Laptop GPU (6 GB). ImageNet weights are downloaded by torchvision on first use.

## How to run

1. **`Phase 1.ipynb`:** run once. It writes `phase1_outputs/image_catalog.csv`, which both approaches read.
2. **`approche1.ipynb`:** run from the top.
   - Section 5 has one cell per backbone. Every finished (backbone, classifier) pair is saved to `backbone_comparison_<dataset>.csv` and skipped on the next run.
   - Section 6 runs the ablation and tuning, Section 7 refits the final models, and Section 8 evaluates the test set once.
3. **`approche2.ipynb`:** set `DATASET`, `MAX_CLASSES` and the defaults in Section 3.
   - Run the experiment cells you need in Section 6. Each finished fold is saved, so an interrupted run resumes.
   - `FOLDS_TO_RUN = 1` gives a quick first pass.
   - Sections 6.6–6.9 are the remaining ablations. Their flags in Section 5 default to `False`. Section 6.10 is a new pass: change the input mode or dataset and re-run from Section 1.
   - Then run Sections 7–8. Section 8.3 scores the Bayesian and pruned models on the test set.

## Conventions

- **Split:** per eye, 20% of the images go to test and the rest are split into k folds (k = 4). The split is seeded (`SEED = 42`).
- **Test set:** every search and every choice uses the training folds only. The test set is evaluated once, at the end.
- **Caching:** cached files (strips, features, models) are named by a hash of their settings. Changing a setting creates a new file instead of reusing a stale one.
- **Metrics:**
  - Identification: rank-1, rank-5 and the CMC curve.
  - Verification: EER and TAR@FAR.
  - A 95% Wilson interval on test rank-1.
  - Approach 2 also reports the calibration error (ECE) and predictive uncertainty.
