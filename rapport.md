# Iris recognition: project report

Every number in this report is read from the saved outputs of the notebooks and from the result files they write (`phase1_outputs/`, `approach1_outputs/`, `approach2_outputs/`, `approach3_outputs/`).

| Part | Notebook | Dataset used for the reported results | Status |
|---|---|---|---|
| 1. Dataset import and analysis | `Phase 1.ipynb` | all five corpora | done |
| 2. Approach 1: frozen CNN features + machine-learning classifier | `approche1.ipynb` | CASIA-Iris-Thousand, 2,000 eyes; k-fold also on IITD, MMU and CASIA-Iris-Interval | done, including the ablation and the test evaluation |
| 3. Approach 2: end-to-end deep learning | `approche2.ipynb` | IITD, subset of 100 eyes; k-fold also on all 435 IITD eyes and CASIA-Iris-Thousand, 2,000 eyes | done, including all ablations and the test evaluation on the IITD subset |
| 4. Approach 3: segmentation → feature extraction → classification | `approche3.ipynb` | CASIA-Iris-Thousand, 2,000 eyes; MMU, 90 eyes; IITD, 435 eyes; CASIA-Iris-Interval, 349 eyes | done, including all ablations and the test evaluation on the four datasets |

The identity unit is **one eye** (`subject-eye`). Left and right irises of the same person are different classes. All recognition results are **closed-set**: every test eye also has training images. Selection uses the training folds only. The test split is kept for the final evaluation; for Approach 3 it was scored in two runs (Section 4.2).

## Best test results

| Approach | Configuration | Dataset | Eyes | Test probes | Test rank-1 | Test EER |
|---|---|---|---:|---:|---:|---:|
| 1 | DenseNet-121 features + MLP | CASIA-Iris-Thousand | 2,000 | 4,000 | **0.821** [0.809, 0.833] | **0.039** |
| 2 | Fine-tuned ResNet-50 + ArcFace | IITD subset | 100 | 100 | **1.000** [0.963, 1.000] | **0.000** |
| 3 | GMM segmentation + fused 1-D log-Gabor, 2-D Gabor and DCT codes, Hamming distance (tuned encoders) | CASIA-Iris-Thousand | 2,000 | 4,000 | **0.9795** [0.9746, 0.9835] | 0.0130 |
| 3 | IDO segmentation + fused 1-D log-Gabor and 2-D Gabor codes (tuned encoders) | MMU | 90 | 90 | **0.9889** [0.9397, 0.9980] | 0.0057 |
| 3 | GMM segmentation (300 training images) + SIFT voting | IITD | 435 | 448 | **0.9978** [0.9875, 0.9996] | 0.0000 |
| 3 | GMM segmentation + SIFT voting (full radial range) | CASIA-Iris-Interval | 349 | 449 | **1.0000** [0.9915, 1.0000] | 0.0000 |

Approaches 1 and 3 use the same Thousand split (`e0b141399b`), so their test numbers can be compared directly. On that split, Approach 3 reaches 0.9795 rank-1 and Approach 1 reaches 0.821. The Approach 3 rows are the configurations selected by k-fold on each dataset. The Approach 2 test result of 1.000 comes from 100 IITD eyes with 100 test probes. Approach 2 was also run on all 2,000 Thousand eyes with the same split, using k-fold only: ResNet-50 with softmax reaches 0.8496.

---

# Part 1: Dataset import and baseline analysis

Source: `Phase 1.ipynb`. Every number below is read from the files in `phase1_outputs/`. The notebook writes those files when it runs.

## 1.1 What was done

- The notebook imports every corpus under `Dataset/` and opens every image: **28,615 images, 0 read failures, 0 filename/folder mismatches**.
- Five corpora were indexed into one catalog (`phase1_outputs/image_catalog.csv`): CASIA-Iris-Thousand, CASIA-Iris-Interval, IITD, MMU, I-SOCIAL-DB.
- `iris_thousands.csv` was checked against the files on disk. It is an index of CASIA-Iris-Thousand, not a sixth corpus.
- The identity unit is **one eye** (`subject-eye`, for example `437-R`). Left and right irises of the same person are different biometric instances and are not merged.

## 1.2 Inventory

| Dataset | Images | Subjects | Eye-classes | Resolution | Stored as | Median file size |
|---|---:|---:|---:|---|---|---:|
| CASIA-Iris-Thousand | 20,000 | 1,000 | 2,000 | 640×480 | gray (L) | 24.8 KB |
| CASIA-Iris-Interval | 2,639 | 249 | 395 | 320×280 | gray (L) | 12.0 KB |
| IITD | 2,240 | 224 | 435 | 320×240 | RGB, channels identical | 225.1 KB |
| MMU | 450 | 45 | 90 | 320×240 | RGB, constant channel gap of 12 | 225.1 KB |
| I-SOCIAL-DB | 3,286 | 400 | 800 | mostly 350×300 (8 sizes, all height 300) | RGB, real color | 54.2 KB |

- Thousand, Interval, IITD, and MMU are near-infrared close-ups. I-SOCIAL-DB is visible-light imagery collected from the web.
- IITD is gray written as RGB: all three channels are identical on every image.
- MMU has a channel gap of exactly 12 on every image, which is a small systematic offset and not real color.
- `Dataset/I-SOCIAL-DB (online)/` is an empty duplicate. The files are in `Dataset/I-SOCIAL-DB/I-SOCIAL-DB (online)/`.
- `legend_circles.txt` in I-SOCIAL-DB is a column legend and not a label. The notebook skips it.

![Samples from each dataset](phase1_outputs/samples.png)

*Four different subjects per dataset. Rows: Thousand, Interval, IITD, MMU, I-SOCIAL-DB. The first four rows are gray near-infrared close-ups. The last row is visible-light color and varies in framing, skin, and eye color.*

## 1.3 Class balance

| Dataset | Eye-classes | Images per eye (min / median / max) | Eyes with 1 image | Eyes with fewer than 5 |
|---|---:|---|---:|---:|
| CASIA-Iris-Thousand | 2,000 | 10 / 10 / 10 | 0 | 0 |
| CASIA-Iris-Interval | 395 | 1 / 7 / 26 | **23** | 57 |
| IITD | 435 | 4 / 5 / 10 | 0 | 3 |
| MMU | 90 | 5 / 5 / 5 | 0 | 0 |
| I-SOCIAL-DB | 800 | 2 / 4 / 6 | 0 | 450 |

![Images per eye-class](phase1_outputs/images_per_class.png)

*Thousand and MMU are perfectly flat. IITD concentrates at 5 images per eye with a few eyes at 10. Interval spreads from 1 to 26. I-SOCIAL-DB sits between 2 and 6.*

- Thousand has exactly 10 images for every eye.
- Interval has 23 eyes with a single image, and 372 of its 395 eyes are usable for a hold-out split.
- IITD has 10 images per subject but not 5 per eye.

### Eye coverage

| Dataset | Subjects | Both eyes | Left only | Right only |
|---|---:|---:|---:|---:|
| CASIA-Iris-Thousand | 1,000 | 1,000 | 0 | 0 |
| CASIA-Iris-Interval | 249 | 146 | 52 | 51 |
| IITD | 224 | 211 | 13 | 0 |
| MMU | 45 | 45 | 0 | 0 |
| I-SOCIAL-DB | 400 | 400 | 0 | 0 |

- Interval is missing one eye for 103 of its 249 subjects.
- IITD has 13 subjects with no right-eye images, so a left/right pair cannot be assumed there.

## 1.4 Photometry

Luminance statistics are computed on every image. For RGB files, luminance is 0.299R + 0.587G + 0.114B.

| Dataset | Mean luminance | Std | Dynamic range (p99 − p1) | Saturated fraction (≥250) | Sharpness |
|---|---:|---:|---:|---:|---:|
| CASIA-Iris-Thousand | 89.57 | 31.69 | 144.0 | 0.00 | 1.96 |
| CASIA-Iris-Interval | 175.11 | 49.45 | 213.0 | 0.06 | 5.21 |
| IITD | 119.04 | 63.78 | 245.0 | 0.01 | 10.54 |
| MMU | 167.33 | 52.59 | 228.7 | 0.00 | 5.06 |
| I-SOCIAL-DB | 126.33 | 44.76 | 176.6 | 0.00 | 4.13 |

![Photometry by dataset](phase1_outputs/photometry.png)

*Median per-image mean luminance, luminance spread, and horizontal gradient energy. Outliers are hidden.*

- Thousand is the darkest and softest set (mean 89.57, sharpness 1.96).
- Interval is the brightest and has the largest saturated share (0.06).
- IITD has the highest contrast and the highest sharpness (std 63.78, sharpness 10.54).
- The five sets differ in exposure and sharpness, so a model trained on one set meets a different pixel distribution on another.
- The saturated fraction is a proxy for specular reflection. It is not a glasses label, because no file marks glasses.
- Sharpness is the mean absolute horizontal gradient. It compares datasets and is not an optical focus measure.

## 1.5 I-SOCIAL-DB ground truth

I-SOCIAL-DB is the only corpus with labels that can score a segmenter: 3,286 images, each with a binary mask and a circle file (pupil x, y, r and iris x, y, r).

| Check | Result |
|---|---|
| Images with both a circle file and a mask | 3,286 of 3,286 |
| Pupil radius smaller than iris radius | 3,286 of 3,286 |
| Mask size equals image size | 3,286 of 3,286 |
| Pupil circle fully inside the image frame | 3,286 of 3,286 |
| Iris circle fully inside the image frame | 3,284 of 3,286 |
| Mask values | 0 and 255 only |

| Quantity | Median | Mean | Min | Max |
|---|---:|---:|---:|---:|
| Pupil radius (px) | 13.98 | 15.19 | 4.13 | 52.68 |
| Iris radius (px) | 53.77 | 56.05 | 22.39 | 137.02 |
| Pupil / iris radius (dilation) | 0.261 | 0.271 | 0.096 | 0.571 |
| Mask coverage (fraction of image) | 0.055 | 0.066 | 0.010 | 0.429 |
| Distance between pupil and iris centers (px) | 3.61 | 3.92 | 0.17 | 19.38 |

![I-SOCIAL-DB geometry](phase1_outputs/isocial_geometry.png)

*Left: pupil radius against iris radius. Middle: pupil/iris radius ratio. Right: mask pixels over image pixels.*

![I-SOCIAL-DB example](phase1_outputs/isocial_example.png)

*Image, mask, and published circles for `303_002_L`. The mask follows the visible iris and excludes the pupil and the specular highlight. The pupil and iris circles are not concentric.*

- The mask covers a small part of the frame (median 5.5%). A segmenter that predicts only background reaches about 94.5% pixel accuracy, so report IoU or Dice and not pixel accuracy.
- The pupil and iris centers are offset by a median of 3.61 px, so a concentric two-circle model fits imperfectly.
- Two iris circles extend past the image border, so a pipeline that crops by the iris circle needs padding.
- Pupil radius spans 4 to 53 px, so the dataset covers small and large pupils and wide variation in zoom.

## 1.6 Thousand index file

`iris_thousands.csv` has 20,000 rows with the columns `Label` and `ImagePath`. The paths point to a Kaggle directory. After rewriting the prefix to `Dataset/CASIA-Iris-Thousand/CASIA-Iris-Thousand/`:

- every path exists on disk;
- every `Label` matches the subject and eye in its path;
- the file set equals the files on disk, with none extra and none missing;
- there are 2,000 labels with 10 images each.

## 1.7 Baseline protocol that follows from the analysis

| Step | Dataset | Rule |
|---|---|---|
| 1 | CASIA-Iris-Thousand | Primary recognition set. Hold out the same number of images per eye, for example 2 test and 8 train, or a fixed probe. |
| 2 | IITD | Stratify by eye-class. Do not assume a left/right pair for a subject. |
| 3 | MMU | Sanity check only. It has 45 people, so a high accuracy here is not the result. |
| 4 | CASIA-Iris-Interval | Isolate the 23 single-image eyes before any hold-out split. Do not use a random image split, because eyes with 20 or more images would dominate accuracy. |
| Segmentation | I-SOCIAL-DB | The only set with ground truth. It is visible color, so measure the domain shift before using a segmenter trained there on the near-infrared sets. |

## 1.8 Limitations

- The saturated fraction is a specular proxy and not a glasses label.
- Sharpness is a comparison score across datasets.
- The I-SOCIAL-DB channel check covers a 40-image sample. Its color is plainly real.
- CASIA, IITD, and MMU have no masks or circles, so a segmenter can be judged only visually on them.

## 1.9 Files

| File | Content |
|---|---|
| `phase1_outputs/image_catalog.csv` | One row per image (28,615 rows) |
| `phase1_outputs/inventory.csv` | Per-dataset counts, size, mode |
| `phase1_outputs/class_balance.csv` | Images per eye-class |
| `phase1_outputs/eye_coverage.csv` | Subjects with left, right, or both eyes |
| `phase1_outputs/photometry_medians.csv` | Median photometry per dataset |
| `phase1_outputs/isocial_labels.csv` | Circles, masks, and geometry checks for I-SOCIAL-DB |
| `phase1_outputs/baseline_brief.txt` | Plain-text baseline summary |

---

# Part 2: Approach 1, frozen CNN features + machine-learning classifier

Source: `approche1.ipynb`. Results: `approach1_outputs/results/`.

## 2.1 Protocol

- **Data:** CASIA-Iris-Thousand, all 2,000 eyes, 20,000 images, seed 42, split `e0b141399b`. The same protocol was also run as k-fold on IITD (435 eyes), MMU (90 eyes) and CASIA-Iris-Interval (349 eyes with at least 4 images). Those three comparisons are training-fold results, not a second test evaluation.
- **Split:** for every eye, 2 images go to the test set (4,000 probes) and 8 to training (16,000). Each eye's training images get a fold id for a 4-fold cross-validation.
- **Selection:** backbone comparison, ablation and tuning use the training folds only. The test set is used once, at the end.
- **Metrics:**
  - Closed-set identification: rank-1, rank-5 and the CMC curve.
  - Verification: equal error rate (EER) and true-accept rate at a fixed false-accept rate (TAR@FAR), computed from genuine scores (probe vs its own eye) and impostor scores (probe vs every other eye).
  - A 95% Wilson interval on test rank-1.

## 2.2 Preprocessing

![Preprocessing steps](approach1_outputs/results/preprocessing_steps_CASIA-Iris-Thousand_1785.png)

*From the gray image to the cached strip: specular opening, pupil (Hough + integro-differential refinement), limbus on the lateral arcs, rubber-sheet unwrap to 64×512, masks for highlights, lashes and the upper eyelid sector, then CLAHE.*

| Measure (CASIA-Iris-Thousand, all 20,000 images) | Value |
|---|---:|
| Pupil found by Hough | 99.6% |
| Limbus search hit its range edge | 11.6% |
| Passed quality control (QC) | 88.1% |
| Median iris / pupil radius | 2.52 |
| Valid (unmasked) pixels per strip | 72% |

Images that fail QC are kept, so that a segmentation error never changes the split.

## 2.3 Features and classifiers

- **Features:** each strip goes through a frozen ImageNet CNN. Several intermediate layers ("taps") are globally average-pooled, signed-square-rooted and L2-normalized, then concatenated. Nothing in the CNN is trained.
- **Pipeline:** standardize, then PCA, then L2-normalize. These steps are fitted on training images only. The backbone comparison used 256 PCA components without whitening.
- **Template matchers:**
  - `nn_matcher`: the score of an eye is the best cosine similarity to any of its gallery images.
  - `centroid`: cosine similarity to the mean of the eye's gallery images.
  - `knn`: the k most similar gallery images vote, weighted by similarity.
- **Learned classifiers:** logistic regression, ridge, LDA, linear SVM, RBF SVM, MLP, sklearn SVC (`SVM`) and sklearn k-NN (`KNN`).
- **Not run, lack of resources:** random forest needs about 45 GiB for 2,000 eyes, and this PC has about 7 GiB free. sklearn `SVM` on DenseNet-121 and Inception-v3, and `svm_rbf` on Inception-v3, were skipped because RBF scoring on 2,000 eyes takes about 3 hours per fold. DenseNet-121 `svm_rbf` was run and reached k-fold rank-1 0.679. Finished scores already obtained are kept.

## 2.4 Backbone comparison (4-fold cross-validation on the training images)

Rank-1, mean of 4 folds. A dash means the pair was not run.

| Backbone | dim | nn_matcher | knn | lda | svm_linear | mlp | SVM (RBF) | KNN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AlexNet | 4,608 | 0.499 | 0.493 | 0.484 | 0.580 | 0.599 | 0.446 | 0.307 |
| VGG-16 | 5,120 | 0.358 | 0.357 | 0.459 | 0.493 | 0.503 | 0.352 | 0.209 |
| ResNet-50 | 3,584 | 0.594 | 0.586 | 0.683 | 0.695 | 0.693 | 0.565 | 0.393 |
| ResNet-101 | 3,584 | 0.551 | 0.543 | 0.648 | 0.664 | 0.661 | 0.524 | 0.349 |
| **DenseNet-121** | 2,560 | **0.634** | **0.621** | **0.714** | **0.738** | **0.720** | – | 0.426 |
| Inception-v3 | 3,104 | 0.463 | 0.459 | 0.571 | 0.605 | 0.602 | – | 0.287 |

![Backbone comparison](approach1_outputs/results/backbone_comparison_CASIA-Iris-Thousand.png)

| Backbone | Best rank-1 (classifier) | Lowest EER (classifier) |
|---|---|---|
| DenseNet-121 | **0.738** ± 0.007 (svm_linear) | **0.048** (mlp) |
| ResNet-50 | 0.695 ± 0.003 (svm_linear) | 0.050 (mlp) |
| ResNet-101 | 0.664 ± 0.003 (svm_linear) | 0.052 (mlp) |
| Inception-v3 | 0.605 ± 0.006 (svm_linear) | 0.059 (mlp) |
| AlexNet | 0.599 ± 0.002 (mlp) | 0.061 (mlp) |
| VGG-16 | 0.503 ± 0.002 (mlp) | 0.070 (mlp) |

The notebook ranks the backbones as DenseNet-121 > ResNet-50 > ResNet-101 > Inception-v3 > AlexNet > VGG-16.

- **DenseNet-121 is the best backbone with every classifier run on it**, despite having the smallest feature vector (2,560).
- **Depth alone does not help.** ResNet-101 is below ResNet-50 with every classifier, and VGG-16 is below the much smaller AlexNet.
- **Learned linear classifiers beat template matching** in this comparison (DenseNet-121: 0.738 for svm_linear vs 0.634 for nn_matcher). The MLP gives the lowest EER on every backbone.
- The sklearn SVC with an RBF kernel (`SVM`) is weaker than the linear SVM on the four backbones where both were run.

## 2.5 Ablation

The feature and pipeline ablation varied one factor at a time on all six backbones, with `nn_matcher` and LDA. The notebook chose settings by the mean rank-1 of those two classifiers. Inception-v3 cannot take a 64×512 input, so that size was skipped for this backbone.

| Backbone | Selected taps | Pooling | Input | Mean rank-1 after whitened PCA 512 |
|---|---|---|---|---:|
| DenseNet-121 | default | avg | 64×512 | **0.741** |
| ResNet-50 | default | avg | 128×512 | 0.732 |
| ResNet-101 | default | avg | 128×512 | 0.698 |
| AlexNet | all | avg+max | 128×512 | 0.652 |
| Inception-v3 | default | avg | 128×512 | 0.624 |
| VGG-16 | all | avg+max | 128×512 | 0.556 |

| Factor | DenseNet-121, mean rank-1 | ResNet-50, mean rank-1 |
|---|---|---|
| taps = last | 0.578 | 0.498 |
| taps = default | **0.674** | **0.639** |
| taps = all | 0.674 | 0.639 |
| pooling = avg | **0.674** | **0.639** |
| pooling = avg + max | 0.656 | 0.620 |
| input 64×512 | **0.679** | 0.623 |
| input 128×512 | 0.674 | **0.639** |
| input 192×768 | 0.643 | 0.621 |

After choosing the input size, PCA and whitening were varied:

| Pipeline change | DenseNet-121 nn_matcher | DenseNet-121 LDA | ResNet-50 nn_matcher | ResNet-50 LDA |
|---|---:|---:|---:|---:|
| PCA 128 | 0.618 | 0.681 | 0.566 | 0.616 |
| PCA 256 | 0.638 | 0.720 | 0.594 | 0.683 |
| PCA 512, no whitening | 0.648 | 0.731 | 0.610 | 0.725 |
| **PCA 512, whitening** | **0.729** | **0.752** | **0.721** | **0.744** |

![Ablation](approach1_outputs/results/ablation_CASIA-Iris-Thousand.png)

- Using only the last layer loses about 0.10 mean rank-1 on DenseNet-121 and ResNet-50 compared with the default taps. AlexNet and VGG-16 do better with all taps.
- Whitened PCA with 512 components gives the largest gain on every backbone.
- The same 53 configurations were then scored with the MLP. The best MLP rank-1 was 0.780 on ResNet-50 and 0.775 on DenseNet-121.

### Extra factors and preprocessing

On the setup selected above, tap normalization, standardization, L2 normalization and PCA were changed one at a time for DenseNet-121 and ResNet-50.

| Change | DenseNet-121 proxy rank-1 | DenseNet-121 MLP | ResNet-50 proxy rank-1 | ResNet-50 MLP |
|---|---:|---:|---:|---:|
| Selected setup | 0.741 | 0.775 | **0.732** | 0.780 |
| `tap_norm` off | **0.750** | **0.785** | 0.726 | 0.782 |
| Standardization off | 0.680 | 0.711 | 0.705 | 0.762 |
| L2 off | 0.731 | 0.669 | 0.725 | 0.666 |
| PCA off | 0.717 | 0.667 | 0.697 | 0.609 |

Turning tap normalization off raises the DenseNet-121 proxy score, so that change was kept for the later tuning. Standardization, L2 normalization and PCA all stay on.

The preprocessing ablation used that DenseNet-121 setup. Each row is k-fold rank-1.

| Preprocessing | nn_matcher | LDA | MLP |
|---|---:|---:|---:|
| Baseline, CLAHE and masks | 0.739 | 0.760 | 0.785 |
| CLAHE off | 0.782 | 0.786 | 0.815 |
| Noise masks off | 0.776 | 0.793 | 0.816 |
| Strip 32×256 | 0.782 | 0.786 | 0.801 |
| Strip 128×512 | 0.745 | 0.762 | 0.785 |
| Radial range 0.00–1.00 | 0.740 | 0.764 | 0.794 |
| Radial range 0.20–0.85 | 0.706 | 0.728 | 0.751 |
| Drop QC failures | 0.820 | 0.858 | 0.879 |

Dropping QC failures keeps 1,753 of 2,000 eyes, so that row is an easier recognition problem and is not comparable with the other rows. On the full set, turning CLAHE off or turning the noise masks off raises MLP rank-1 by about 0.03.

### Other datasets

Section 6.6 repeated the backbone comparison on the training folds of IITD, MMU and CASIA-Iris-Interval, with the default section 5 features. Every classifier finished. These are k-fold scores, not test scores.

| Dataset | Eyes | Best backbone and classifier | k-fold rank-1 | k-fold EER |
|---|---:|---|---:|---:|
| IITD | 435 | DenseNet-121, LDA | **0.988** | 0.006 |
| CASIA-Iris-Interval | 349 | DenseNet-121, LDA | **0.963** | 0.015 |
| MMU | 90 | DenseNet-121, LDA | **0.883** | 0.051 |

DenseNet-121 is again the best backbone on all three datasets. LDA is the best classifier on each of them.

## 2.6 Classifier tuning

Tuning used the DenseNet-121 setup kept after the extra-factor step: default taps, average pooling, input 64×512, tap normalization off, and whitened PCA to 512 dimensions. The MLP grid was included.

| Classifier | Best setting | k-fold rank-1 | k-fold EER |
|---|---|---:|---:|
| MLP | hidden 512, alpha 0.001 | **0.7989** | 0.0478 |
| LDA | shrinkage 0.01 | 0.7811 | 0.0644 |
| svm_linear | C = 10.0 | 0.7754 | 0.0797 |
| knn | k = 5 | 0.7426 | 0.0719 |
| nn_matcher | euclidean | 0.7389 | 0.0719 |
| ridge | alpha = 100 | 0.7152 | 0.0795 |

The saved test evaluation in section 2.7 still uses the earlier final setup: tap normalization on, and the previous classifier settings. The newer tuning scores above are k-fold results only.

## 2.7 Final k-fold and test results

The final models use DenseNet-121 with default taps (`denseblock2`, `denseblock3`, `denseblock4`), average pooling, input 64×512, and whitened PCA to 512 dimensions.

| Classifier | Setting | k-fold rank-1 | Test rank-1 [95% CI] | Test rank-5 | Test EER | TAR@FAR=0.1% | TAR@FAR=1% |
|---|---|---:|---|---:|---:|---:|---:|
| nn_matcher | cosine | 0.729 | 0.761 [0.748, 0.774] | 0.847 | 0.061 | 0.784 | 0.900 |
| knn | k = 3 | 0.732 | 0.763 [0.750, 0.776] | 0.847 | 0.061 | 0.836 | 0.900 |
| lda | shrinkage 0.01 | 0.771 | 0.803 [0.790, 0.815] | 0.867 | 0.057 | 0.829 | 0.910 |
| svm_linear | C = 1.0 | 0.769 | 0.806 [0.794, 0.818] | 0.866 | 0.066 | 0.850 | 0.903 |
| **mlp** | hidden 512 | **0.775** | **0.821 [0.809, 0.833]** | **0.887** | **0.039** | **0.897** | **0.937** |

![Final Approach 1 curves](approach1_outputs/results/curves_CASIA-Iris-Thousand_densenet121_771766.png)

- The **MLP is the best final model**, with test rank-1 0.821 and the lowest test EER, 0.039.
- Test rank-1 is 0.032–0.046 above the k-fold estimate for every final classifier. The final gallery has 8 images per eye, while each k-fold gallery has 6.
- Compared with the earlier ResNet-50 test baseline, whose best rank-1 was 0.653 for `nn_matcher`, the selected DenseNet-121 pipeline raises test rank-1 substantially.

### Error analysis of the MLP

| Group | Probes | Test rank-1 |
|---|---:|---:|
| Left eyes | 2,000 | 0.818 |
| Right eyes | 2,000 | 0.825 |
| QC passed | 3,533 | **0.885** |
| QC failed | 467 | **0.336** |

716 of 4,000 probes are misidentified. Segmentation quality is the main error source.

![Approach 1 errors](approach1_outputs/results/errors_CASIA-Iris-Thousand_densenet121_771766.png)

---

# Part 3: Approach 2, end-to-end deep learning

Source: `approche2.ipynb`. Results: `approach2_outputs/results/`. Training ran on an RTX 3060 Laptop GPU.

## 3.1 Protocol

- **Data:** the main experiments use IITD, a seeded random subset of **100 of 435 eyes**, 500 images, seed 42, split `6eadd037c5`. Section 3.5.6 adds the full datasets.
- **Split:** each eye has 5 images: 1 test image and 4 training images. The training images are divided into 4 folds.
- **Input:** unwrapped iris strip, resized to 224×224. All 500 images passed QC. Inception-v3 uses 299×299, and section 3.5.5 compares the other input modes.
- **Network:** the output-activation, Bayesian and pruning experiments use ImageNet-pretrained ResNet-50. The hidden-activation experiments use IrisNet trained from scratch (0.57 M parameters).
- The network's output gives one score per eye. No separate classifier is used.
- **Done:** the original experiments, all additional ablations in notebook sections 6.6–6.10 (architectures, head hyperparameters, Bayesian settings, training settings, input modes and full datasets), the k-fold summary, and the test evaluation of the selected, Bayesian and pruned models on the 100-eye IITD subset.
- **Not run:** the held-out test evaluation of Approach 2 on full IITD and on CASIA-Iris-Thousand.

The network gives one score per eye. The branches below are the choices studied in this notebook. Rank-1 values are k-fold means on the 100-eye IITD subset, except the test rank-1 noted for ArcFace and the no-fine-tuning sparsity check.

```mermaid
flowchart TD
  A["Approach 2<br/>end-to-end, one score per eye"] --> B["Input"]
  A --> C["Network"]
  A --> D["Output / classification"]
  A --> E["Uncertainty"]
  A --> F["Weight sparsity"]

  B --> B1["Strip 224x224<br/>default"]
  B --> B2["Iris crop"]
  B --> B3["Whole eye"]

  C --> C1["Pretrained, ImageNet"]
  C --> C2["Trained from scratch"]
  C1 --> C1a["ResNet-50<br/>softmax 0.9725"]
  C1 --> C1b["Inception-v3<br/>0.9825"]
  C1 --> C1c["VGG-19<br/>0.2400, unstable"]
  C2 --> C2a["IrisNet<br/>best GELU 0.2025"]
  C2 --> C2b["CNN + ViT 0.1275"]
  C2 --> C2c["Condensed 2-ch 0.0775"]
  C2 --> C2d["Custom CNN 0.0625"]

  D --> D1["Softmax 0.9725"]
  D --> D2["Sigmoid 0.9800"]
  D --> D3["Sparsemax 0.9850"]
  D --> D4["1.5-entmax 0.9775"]
  D --> D5["ArcFace 0.9850<br/>test rank-1 1.00"]

  E --> E1["Bayes-by-Backprop 0.9775"]
  E --> E2["MC dropout 0.9725"]
```

```mermaid
flowchart TD
  P["ResNet-50 + softmax<br/>baseline rank-1 0.9725"] --> Q["Prune during k-fold<br/>then fine-tune"]
  P --> R["Prune the best test model<br/>no fine-tuning"]

  Q --> Q1["Magnitude 50%<br/>0.9725, half the weights zero"]
  Q --> Q2["Magnitude 80%<br/>0.9375"]
  Q --> Q3["Magnitude 90%<br/>0.4550"]
  Q --> Q4["Filter pruning 30%<br/>0.0150, near chance"]

  R --> R0["0% : test rank-1 1.00"]
  R --> R1["30% : 1.00"]
  R --> R2["50% : 0.99"]
  R --> R3["70% : 0.45"]
  R --> R4["80% : 0.06"]
  R --> R5["90% : 0.01"]
  R --> R6["95% : 0.02"]
```

Output heads, Bayesian heads and pruning were run on ResNet-50 with the default strip. They were not crossed with every architecture.

## 3.2 k-fold results

Mean of 4 folds on the training images.

| Experiment | Network | Rank-1 | Rank-1 std | EER | ECE |
|---|---|---:|---:|---:|---:|
| **ArcFace** | ResNet-50 | **0.9850** | 0.0050 | **0.0065** | **0.0297** |
| **Sparsemax** | ResNet-50 | **0.9850** | 0.0050 | 0.0096 | 0.0695 |
| Sigmoid | ResNet-50 | 0.9800 | 0.0100 | 0.0088 | 0.0556 |
| Bayes-by-Backprop | ResNet-50 | 0.9775 | 0.0083 | 0.0138 | 0.0450 |
| 1.5-entmax | ResNet-50 | 0.9775 | 0.0050 | 0.0161 | 0.0595 |
| Softmax (baseline) | ResNet-50 | 0.9725 | 0.0083 | 0.0169 | 0.0399 |
| Magnitude pruning 50% | ResNet-50 | 0.9725 | 0.0083 | 0.0168 | 0.0583 |
| MC dropout | ResNet-50 | 0.9725 | 0.0083 | 0.0127 | 0.0507 |
| Magnitude pruning 80% | ResNet-50 | 0.9375 | 0.0130 | 0.0502 | 0.8172 |
| Magnitude pruning 90% | ResNet-50 | 0.4550 | 0.0594 | 0.2567 | 0.4402 |
| IrisNet, GELU | IrisNet | 0.2025 | 0.0083 | 0.1924 | 0.1395 |
| IrisNet, SiLU | IrisNet | 0.1950 | 0.0384 | 0.1983 | 0.1329 |
| IrisNet, Mish | IrisNet | 0.1725 | 0.0295 | 0.2183 | 0.0823 |
| IrisNet, Leaky ReLU | IrisNet | 0.1525 | 0.0512 | 0.2225 | 0.1013 |
| IrisNet, ReLU | IrisNet | 0.1225 | 0.0295 | 0.2393 | 0.0745 |
| IrisNet, ELU | IrisNet | 0.0825 | 0.0249 | 0.3015 | 0.0450 |
| Filter pruning 30% | ResNet-50 | 0.0150 | 0.0050 | 0.4988 | 0.0170 |

![Approach 2 k-fold summary](approach2_outputs/results/kfold_summary_IITD.png)

- ArcFace and sparsemax have the highest k-fold rank-1, 0.985. ArcFace also has the lowest EER and the lowest calibration error among the output activations.
- Fine-tuned ResNet-50 is far above IrisNet trained from scratch. The best IrisNet activation, GELU, reaches 0.203 rank-1. Chance on 100 classes is 0.01.
- Among IrisNet activations, GELU and SiLU are the strongest, and ELU is the weakest.
- Magnitude pruning at 50%, followed by fine-tuning, keeps the softmax baseline's rank-1 (0.9725) with half of the weights set to zero (11.99 M non-zero parameters out of 23.71 M).
- At 80% sparsity, rank-1 falls to 0.938 and ECE rises to 0.817. At 90%, rank-1 falls to 0.455.
- Structured pruning of 30% of the filters collapses rank-1 to 0.015.
- Bayes-by-Backprop and MC dropout stay close to the softmax baseline. Their mean mutual information is 0.0034 and 0.0086.

## 3.3 Test results

After the additional ablations, the final models are the softmax baseline and the three highest-ranked k-fold experiments: ArcFace, ArcFace with m = 0.20, and ArcFace with s = 64. Several experiments tied at k-fold rank-1 0.9850. Each final model was refit on the training images or loaded from its saved refit.

| Model | Test rank-1 [95% CI] | Rank-5 | EER | TAR@FAR=0.1% | ECE | Predictive entropy |
|---|---|---:|---:|---:|---:|---:|
| Softmax | 0.99 [0.946, 0.998] | 0.99 | 0.0078 | 0.97 | 0.0568 | 0.318 |
| **ArcFace** | **1.00 [0.963, 1.000]** | **1.00** | **0.0000** | **1.00** | **0.0122** | **0.062** |
| ArcFace, m = 0.20 | 0.99 [0.946, 0.998] | 1.00 | 0.0015 | 0.99 | 0.0128 | 0.040 |
| ArcFace, s = 64 | 0.99 [0.946, 0.998] | 1.00 | 0.0002 | 1.00 | 0.0070 | 0.012 |

![Approach 2 test curves](approach2_outputs/results/curves_IITD_6eadd037c5.png)

- ArcFace identifies all 100 test probes correctly. Both left and right eyes reach rank-1 1.0.
- With only 100 probes, the confidence intervals are wide and overlap.
- ArcFace with s = 64 has the best test calibration (ECE 0.0070).
- The earlier test evaluation, before the additional ablations, included sparsemax (test rank-1 0.99, EER 0.0038, ECE 0.0639) and sigmoid (test rank-1 0.98, EER 0.0056, ECE 0.0903). The latest test file contains the four models in the table above.

![Calibration and uncertainty](approach2_outputs/results/uncertainty_IITD_6eadd037c5.png)

### Pruning robustness without fine-tuning

The best dense test model was pruned at increasing sparsity without fine-tuning.

| Sparsity | Test rank-1 | Test EER |
|---:|---:|---:|
| 0.00 | 1.00 | 0.000 |
| 0.30 | 1.00 | 0.000 |
| 0.50 | 0.99 | 0.002 |
| 0.70 | 0.45 | 0.149 |
| 0.80 | 0.06 | 0.382 |
| 0.90 | 0.01 | 0.484 |
| 0.95 | 0.02 | 0.498 |

![Pruning robustness](approach2_outputs/results/pruning_IITD_6eadd037c5.png)

Without fine-tuning, the model tolerates up to 50% sparsity. With iterative fine-tuning during k-fold, 80% magnitude pruning still reached 0.938.

## 3.4 Bayesian and pruned models on the test set

Section 8.3 scored the Bayesian and pruned models on the same 100 test probes and saved them separately from the table in section 3.3. The latest run reused the saved models.

| Model | Test rank-1 [95% CI] | Rank-5 | EER | ECE | Predictive entropy | Mutual information |
|---|---|---:|---:|---:|---:|---:|
| Bayes-by-Backprop | 0.99 [0.946, 0.998] | 0.99 | 0.0092 | 0.164 | 0.890 | 0.008 |
| MC dropout | 0.98 [0.930, 0.995] | 0.99 | 0.0147 | 0.095 | 0.590 | 0.012 |
| Magnitude pruning 50% | 0.98 [0.930, 0.995] | 0.99 | 0.0126 | 0.071 | 0.418 | 0.000 |
| Magnitude pruning 80% | 0.95 [0.888, 0.979] | 0.99 | 0.0851 | 0.863 | 4.292 | 0.000 |
| Magnitude pruning 90% | 0.43 [0.337, 0.528] | 0.76 | 0.2613 | 0.418 | 4.536 | 0.000 |
| Filter pruning 30% | 0.02 [0.006, 0.070] | 0.05 | 0.5065 | 0.016 | 4.460 | 0.000 |

- Bayes-by-Backprop matches the softmax test rank-1, 0.99, with a higher EER and a higher calibration error.
- MC dropout and 50% magnitude pruning each miss 2 of the 100 probes.
- After fine-tuning, 80% magnitude pruning still reaches test rank-1 0.95. At 90%, rank-1 falls to 0.43.
- Filter pruning of 30% of the filters stays at chance: test rank-1 0.02 on 100 classes.

## 3.5 Additional ablation results

All six additional ablation groups are complete. Sections 3.5.1–3.5.4 use the same 100-eye IITD strip split and change one factor at a time. Every experiment completed all of its folds.

### 3.5.1 Architectures

All networks below use softmax. VGG-19 used batch size 16. The networks trained from scratch used learning rate 1e-3.

| Experiment | Rank-1 | Rank-1 std | EER | ECE | Parameters (M) |
|---|---:|---:|---:|---:|---:|
| ResNet-50, pretrained (baseline) | 0.9725 | 0.0083 | 0.0169 | 0.0399 | 23.71 |
| Inception-v3, pretrained, 299×299 | 0.9825 | 0.0043 | 0.0116 | 0.2087 | 24.63 |
| VGG-19, pretrained | 0.2400 | 0.3811 | 0.3753 | 0.0270 | 139.98 |
| IrisNet, GELU, from scratch (baseline) | 0.2025 | 0.0083 | 0.1924 | 0.1395 | 0.57 |
| `cnn_vit`, from scratch | 0.1275 | 0.0471 | 0.2298 | 0.0635 | 1.40 |
| `condensed2ch`, from scratch | 0.0775 | 0.0148 | 0.2716 | 0.0460 | 0.16 |
| `custom_cnn`, from scratch | 0.0625 | 0.0179 | 0.3233 | 0.0525 | 1.88 |

- Inception-v3 reaches 0.9825, slightly above ResNet-50 at 0.9725, but its ECE is higher: 0.2087 against 0.0399.
- VGG-19 is unstable across folds: rank-1 is 0.02, 0.01, 0.03 and 0.90. In the first three folds, early stopping restored epoch 4, 1 or 1.
- The three additional networks trained from scratch reach 0.0625–0.1275, below IrisNet with GELU (0.2025).

### 3.5.2 Head hyperparameters

| Experiment | Rank-1 | Rank-1 std | EER | ECE |
|---|---:|---:|---:|---:|
| ArcFace, s = 30, m = 0.30 (baseline) | 0.9850 | 0.0050 | 0.0065 | 0.0297 |
| ArcFace, s = 16 | 0.9800 | 0.0071 | 0.0078 | 0.0661 |
| ArcFace, s = 64 | 0.9850 | 0.0087 | 0.0074 | 0.0140 |
| ArcFace, m = 0.20 | 0.9850 | 0.0087 | 0.0050 | 0.0193 |
| ArcFace, m = 0.50 | 0.9775 | 0.0109 | 0.0083 | 0.0224 |
| Softmax, label smoothing 0 (baseline) | 0.9725 | 0.0083 | 0.0169 | 0.0399 |
| Softmax, label smoothing 0.05 | 0.9775 | 0.0043 | 0.0124 | 0.1563 |
| Softmax, label smoothing 0.10 | 0.9800 | 0.0000 | 0.0128 | 0.2341 |
| Entmax, alpha = 1.5 (baseline) | 0.9775 | 0.0043 | 0.0161 | 0.0595 |
| Entmax, alpha = 1.3 | 0.9775 | 0.0043 | 0.0121 | 0.0428 |
| Entmax, alpha = 1.7 | 0.9750 | 0.0112 | 0.0110 | 0.0779 |

- The best rank-1 remains 0.9850, reached by default ArcFace, ArcFace with s = 64 and ArcFace with m = 0.20. The margin of 0.20 gives the lowest EER in this table, 0.0050. The scale of 64 gives the lowest ECE, 0.0140.
- Label smoothing raises softmax rank-1 from 0.9725 to 0.9775 and 0.9800, while ECE rises from 0.0399 to 0.1563 and 0.2341.
- Changing the entmax alpha keeps rank-1 within 0.0025 of the default.

### 3.5.3 Bayesian settings

| Experiment | Rank-1 | Rank-1 std | EER | ECE | Mutual information |
|---|---:|---:|---:|---:|---:|
| Bayes-by-Backprop, σ = 0.05, KL = 1e-3 (baseline) | 0.9775 | 0.0083 | 0.0138 | 0.0450 | 0.0034 |
| Bayes-by-Backprop, σ = 0.01 | 0.9750 | 0.0050 | 0.0158 | 0.0711 | 0.0062 |
| Bayes-by-Backprop, σ = 0.10 | 0.9775 | 0.0148 | 0.0197 | 0.0669 | 0.0044 |
| Bayes-by-Backprop, KL = 1e-4 | 0.9725 | 0.0043 | 0.0165 | 0.0405 | 0.0031 |
| Bayes-by-Backprop, KL = 1e-2 | 0.9650 | 0.0112 | 0.0224 | 0.0576 | 0.0048 |
| MC dropout, p = 0.3, T = 20 (baseline) | 0.9725 | 0.0083 | 0.0127 | 0.0507 | 0.0086 |
| MC dropout, p = 0.1 | 0.9725 | 0.0043 | 0.0130 | 0.0475 | 0.0021 |
| MC dropout, p = 0.5 | 0.9675 | 0.0083 | 0.0154 | 0.0820 | 0.0258 |
| MC dropout, T = 5 | 0.9700 | 0.0100 | 0.0145 | 0.0511 | 0.0065 |
| MC dropout, T = 40 | 0.9725 | 0.0083 | 0.0126 | 0.0479 | 0.0086 |

- All Bayesian variants reach rank-1 between 0.9650 and 0.9775. None improves on the rank-1 of its default Bayesian baseline.
- Raising the KL weight to 1e-2 gives the lowest Bayes-by-Backprop rank-1, 0.9650.
- MC dropout with p = 0.5 has the highest mutual information, 0.0258, and the highest ECE among the MC-dropout runs, 0.0820.

### 3.5.4 Training settings

| Experiment | Rank-1 | Rank-1 std | EER | ECE |
|---|---:|---:|---:|---:|
| Default augmentation, AdamW, lr = 2e-4, full fine-tuning (baseline) | 0.9725 | 0.0083 | 0.0169 | 0.0399 |
| Augmentation off | 0.9625 | 0.0130 | 0.0217 | 0.1733 |
| Stronger augmentation | 0.9775 | 0.0043 | 0.0138 | 0.0449 |
| AdamW, lr = 1e-4 | 0.9500 | 0.0122 | 0.0283 | 0.2010 |
| AdamW, lr = 5e-4 | 0.9850 | 0.0050 | 0.0146 | 0.0258 |
| SGD, lr = 1e-3 | 0.0325 | 0.0083 | 0.4860 | 0.0191 |
| Frozen backbone, output layer only | 0.4000 | 0.0453 | 0.1934 | 0.3833 |

- AdamW at lr = 5e-4 gives the best training-setting result, rank-1 0.9850.
- Removing augmentation lowers rank-1 to 0.9625 and raises ECE to 0.1733. Stronger augmentation raises rank-1 to 0.9775.
- SGD at lr = 1e-3 reaches only 0.0325. Training only the output layer on a frozen backbone reaches 0.4000, compared with 0.9725 for full fine-tuning.

### 3.5.5 Input modes

The same 100 IITD eyes and split, with ResNet-50 and 224×224 inputs.

| Pass | Output | Folds | Rank-1 | Rank-1 std | Rank-5 | EER | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| `strip` (baseline) | Softmax | 4 | 0.9725 | 0.0083 | 0.9775 | 0.0169 | 0.0399 |
| `strip` (baseline) | ArcFace | 4 | 0.9850 | 0.0050 | 0.9875 | 0.0065 | 0.0297 |
| `eye` | Softmax | 4 | 0.9975 | 0.0043 | 1.0000 | 0.0033 | 0.1157 |
| `eye` | ArcFace | 4 | 1.0000 | 0.0000 | 1.0000 | 0.0016 | 0.1217 |
| `crop` | Softmax | 4 | 0.9900 | 0.0071 | 0.9900 | 0.0048 | 0.0343 |
| `crop` | ArcFace | 4 | 0.9925 | 0.0043 | 0.9925 | 0.0039 | 0.0409 |

- The whole-eye input gives the highest rank-1: 0.9975 with softmax and 1.0000 with ArcFace. The iris crop is second, and the unwrapped strip is third.
- The whole-eye input has the highest calibration error, 0.1157–0.1217. Whole-eye images also contain the area around the iris, so this comparison does not show whether the network relies only on the iris.

### 3.5.6 Full datasets

Full IITD and CASIA-Iris-Thousand use strip inputs and ResNet-50. Their splits, `d028ffad46` and `e0b141399b`, contain the same training and test images and folds as Approach 1. Full IITD uses 3 folds because some eyes have only 3 training images.

| Pass | Output | Folds | Rank-1 | Rank-1 std | Rank-5 | EER | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| IITD, 100 eyes | Softmax | 4 | 0.9725 | 0.0083 | 0.9775 | 0.0169 | 0.0399 |
| IITD, 100 eyes | ArcFace | 4 | 0.9850 | 0.0050 | 0.9875 | 0.0065 | 0.0297 |
| IITD, all 435 eyes | Softmax | 3 | 0.9765 | 0.0072 | 0.9860 | 0.0153 | 0.0153 |
| IITD, all 435 eyes | ArcFace | 3 | 0.9860 | 0.0016 | 0.9910 | 0.0057 | 0.0100 |
| CASIA-Iris-Thousand, 2,000 eyes | Softmax | 4 | 0.8496 | 0.0025 | 0.8965 | 0.0839 | 0.0624 |
| CASIA-Iris-Thousand, 2,000 eyes | ArcFace | 4 | 0.4942 | 0.0382 | 0.7171 | 0.0620 | 0.5312 |

- On all 435 IITD eyes, ArcFace reaches 0.9860 and softmax 0.9765.
- On CASIA-Iris-Thousand, softmax is better for identification: rank-1 0.8496, against 0.4942 for ArcFace. ArcFace has a lower EER (0.0620 against 0.0839) and a much higher ECE (0.5312). Its accuracy, computed from the highest score, averages 0.5336, which differs from its rank-1 because rank-1 counts tied scores against the true class.
- These two full-dataset runs have k-fold results only. Their held-out test sets were not evaluated.

---

# Part 4: Approach 3, segmentation → feature extraction → classification

Source: `approche3.ipynb`. Results: `approach3_outputs/results/`. The notebook ran from the first cell to the last without errors, and every configuration below has all of its folds.

## 4.1 Method

The method is a chain of three separate stages, and the notebook swaps them independently.

| Stage | Options | Reference |
|---|---|---|
| Segmentation | `a1`: Approach 1 localizer, Hough pupil + IDO | Approach 1 |
| | `ido`: Daugman integro-differential operator | Aiyeniko et al. (paper 1) |
| | `canny_hough`: Canny edges + circular Hough transform | Farouk et al. (paper 9) |
| | `gmm`: GMM pupil + MIGREP limbus, without the Faster R-CNN eye box | Li et al. (paper 15) |
| Normalization | Daugman rubber sheet + noise mask | |
| Features | 1-D log-Gabor, 2-D Gabor and DCT binary codes, their three pairwise fusions and the three-code fusion, SIFT keypoints | paper 1; log-Gabor template also paper 9 |
| | normalized strip as CNN input | paper 9 |
| Decision | masked Hamming distance with rotation shifts | papers 1 and 9 |
| | SIFT keypoint voting | paper 1 |
| | CNN + softmax | paper 9 |

On the near-infrared sets, the pupil GMM is trained on pseudo-labels from the `a1` localizer on training images that pass QC. On Thousand it used 127 images.

![Iris strips produced by each segmenter](approach3_outputs/results/strips_CASIA-Iris-Thousand.png)

*Three Thousand eyes unwrapped with each segmenter. Black areas are masked out.*

![Binary iris codes of one eye](approach3_outputs/results/codes_CASIA-Iris-Thousand.png)

*One strip and its three binary codes. Masked bits are gray.*

## 4.2 Protocol

| Dataset | Eyes | Images | Train | Test probes | Folds | Split |
|---|---:|---:|---:|---:|---:|---|
| CASIA-Iris-Thousand | 2,000 | 20,000 | 16,000 | 4,000 | 4 | `e0b141399b` |
| MMU | 90 | 450 | 360 | 90 | 4 | `96db3e6156` |
| IITD | 435 | 2,240 | 1,792 | 448 | 3 | `d028ffad46` |
| CASIA-Iris-Interval | 349 | 2,556 | 2,107 | 449 | 3 | `7ff9610d7a` |

- All four use seed 42 and the same split files as Approach 1. IITD and Interval use 3 folds because some eyes have only 3 training images. Interval keeps the 349 eyes that have at least 4 images.
- Every study in Sections 4.4–4.10 uses the training folds only. The final configuration of each dataset is the one with the best k-fold rank-1, and the test set is not used to choose it.
- Between 833 and 881 matching configurations were compared per dataset. The best k-fold score of so many is slightly optimistic, and differences of a few thousandths should not be over-read.
- An earlier run had already scored 11 configurations on the Thousand and MMU test sets. This run scored a larger set, again selected by k-fold.

## 4.3 Segmentation quality

Heuristic QC on the near-infrared images. Thousand uses all images, and the other sets use their training images.

| Segmenter | Thousand QC pass | Thousand time | MMU QC pass | MMU time | IITD QC pass | IITD time | Interval QC pass | Interval time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a1 | 82.8% | 13.3 ms | 96.1% | 10.9 ms | 91.3% | 17.1 ms | 92.6% | 20.8 ms |
| ido | 72.8% | 8.6 ms | 96.4% | 5.9 ms | 87.7% | 11.0 ms | 77.1% | 12.6 ms |
| canny_hough | 43.0% | 112.2 ms | 85.3% | 57.3 ms | 51.4% | 220.6 ms | 60.2% | 270.8 ms |
| gmm | 95.6% | 295.0 ms | 85.6% † | 160.4 ms | 92.2% | 341.1 ms | 92.5% | 409.0 ms |

† **The MMU GMM boundaries are not valid.** They come from a file cached on December 12 that the current code does not reproduce: recomputing them lowers the QC pass rate over all 450 images from 86.4% to 55.6%. This was a separate check whose files are not kept in the results folder. In the six eyes compared visually, both versions are wrong. The cached one draws the pupil circle on the outer edge of the iris, and the recomputed one is too small and often off-center. QC still accepts most of the cached circles, so its pass rate alone does not prove a correct segmentation. The MMU results of `a1`, `ido` and `canny_hough` reproduce exactly, and the selected MMU configuration uses `ido`. All MMU rows based on `gmm` are marked † and say nothing reliable about the GMM method.

![Random Thousand eyes with the boundaries of each segmenter](approach3_outputs/results/segmenters_random_CASIA-Iris-Thousand.png)

![Thousand eyes where the segmenters disagree most](approach3_outputs/results/segmenters_disagree_CASIA-Iris-Thousand.png)

*Top: random eyes. Bottom: eyes where the segmenters disagree most. Green is the pupil and orange the limbus. Glasses and reflections cause many of the visible failures.*

![Agreement between segmenters on Thousand](approach3_outputs/results/segmenter_agreement_CASIA-Iris-Thousand.png)

On 400 Thousand images, `a1`, `ido` and `gmm` agree with a mean iris-ring IoU of 0.75–0.78. `canny_hough` agrees with them at only 0.37–0.42.

Ground truth on I-SOCIAL-DB (1,642 visible-light images):

| Method | Pupil pass | Limbus pass | Both pass | Ring IoU | Mask IoU |
|---|---:|---:|---:|---:|---:|
| a1 | 0.099 | 0.060 | 0.039 | 0.148 | 0.112 |
| ido | 0.089 | 0.016 | 0.010 | 0.087 | 0.088 |
| canny_hough | 0.429 | 0.322 | **0.276** | 0.479 | 0.426 |
| gmm | 0.022 | 0.361 | 0.015 | **0.508** | 0.383 |

![I-SOCIAL-DB segmentation](approach3_outputs/results/isocial_segmentation.png)

The near-infrared segmenters transfer poorly to visible-light I-SOCIAL-DB. The notebook compares Li et al.'s reported 95.49% of images with both boundaries passing q ≥ 0.9 on near-infrared Thousand with 1.46% on visible-light I-SOCIAL-DB. These are different imaging domains.

## 4.4 Segmenter × feature

Mean k-fold rank-1 with default settings. The best segmenter for each feature is in bold.

### CASIA-Iris-Thousand

| Segmenter | 1-D log-Gabor | 2-D Gabor | DCT | log-Gabor + 2-D Gabor | log-Gabor + DCT | 2-D Gabor + DCT | log-Gabor + 2-D Gabor + DCT | SIFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a1 | 0.8074 | 0.8014 | 0.6812 | 0.8309 | 0.8162 | 0.8061 | 0.8324 | 0.7634 |
| ido | 0.8635 | 0.8514 | 0.8006 | 0.8725 | 0.8691 | 0.8579 | 0.8734 | 0.7916 |
| canny_hough | 0.4414 | 0.3622 | 0.2529 | 0.4488 | 0.4443 | 0.3711 | 0.4457 | 0.4531 |
| gmm | **0.9584** | **0.9559** | **0.9380** | **0.9631** | **0.9629** | **0.9613** | **0.9657** | **0.8853** |

![Segmenter by feature on Thousand](approach3_outputs/results/grid_CASIA-Iris-Thousand.png)

### MMU

| Segmenter | 1-D log-Gabor | 2-D Gabor | DCT | log-Gabor + 2-D Gabor | log-Gabor + DCT | 2-D Gabor + DCT | log-Gabor + 2-D Gabor + DCT | SIFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a1 | 0.8917 | 0.8667 | 0.8694 | 0.8889 | 0.8833 | 0.8806 | 0.8861 | 0.8833 |
| ido | **0.9750** | **0.9833** | **0.9528** | **0.9861** | **0.9861** | **0.9833** | **0.9861** | **0.9611** |
| canny_hough | 0.9000 | 0.8667 | 0.8472 | 0.8944 | 0.9056 | 0.8722 | 0.8972 | 0.9250 |
| gmm | 0.7194 | 0.6917 | 0.6500 | 0.7111 | 0.7472 | 0.6972 | 0.7278 | 0.9056 |

The `gmm` row is affected by the segmentation problem described in Section 4.3 (†).

![Segmenter by feature on MMU](approach3_outputs/results/grid_MMU.png)

### IITD

| Segmenter | 1-D log-Gabor | 2-D Gabor | DCT | log-Gabor + 2-D Gabor | log-Gabor + DCT | 2-D Gabor + DCT | log-Gabor + 2-D Gabor + DCT | SIFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a1 | 0.9899 | 0.9860 | 0.9688 | **0.9894** | **0.9899** | 0.9860 | 0.9871 | 0.9944 |
| ido | 0.9827 | 0.9782 | 0.9543 | 0.9838 | 0.9838 | 0.9783 | 0.9844 | 0.9916 |
| canny_hough | 0.6524 | 0.5967 | 0.4969 | 0.6475 | 0.6539 | 0.5961 | 0.6470 | 0.8745 |
| gmm | **0.9899** | **0.9871** | **0.9776** | 0.9877 | 0.9888 | **0.9877** | **0.9877** | **0.9961** |

![Segmenter by feature on IITD](approach3_outputs/results/grid_IITD.png)

### CASIA-Iris-Interval

| Segmenter | 1-D log-Gabor | 2-D Gabor | DCT | log-Gabor + 2-D Gabor | log-Gabor + DCT | 2-D Gabor + DCT | log-Gabor + 2-D Gabor + DCT | SIFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a1 | 0.9825 | 0.9834 | 0.9758 | 0.9848 | 0.9839 | 0.9843 | 0.9858 | 0.9791 |
| ido | 0.8832 | 0.8794 | 0.8595 | 0.8908 | 0.8875 | 0.8846 | 0.8898 | 0.9312 |
| canny_hough | 0.7987 | 0.7470 | 0.6787 | 0.7949 | 0.8072 | 0.7570 | 0.8006 | 0.8908 |
| gmm | **0.9900** | **0.9938** | **0.9943** | **0.9929** | **0.9938** | **0.9943** | **0.9943** | **0.9919** |

![Segmenter by feature on Interval](approach3_outputs/results/grid_CASIA-Iris-Interval.png)

- **Segmentation matters more than the feature.** On Thousand, the three-code fusion ranges from 0.4457 with `canny_hough` to 0.9657 with `gmm`.
- `gmm` gives the best single result on Thousand, IITD and Interval. `ido` is best on MMU.
- On Thousand with `gmm`, all four fusions beat every single code, and the three-code fusion is best. The two new pairs reach 0.9629 (log-Gabor + DCT) and 0.9613 (2-D Gabor + DCT).
- With default settings, SIFT is the best feature on IITD (0.9961) but the weakest with `gmm` on Thousand (0.8853).
- SIFT tolerates poor segmentation better: with `canny_hough` it is the best feature on all four datasets.

## 4.5 Matcher settings

One factor changes at a time and the best value is kept before the next factor. The reference is the best of the original features on the best segmenter: `gmm` + three-code fusion on Thousand, `ido` + log-Gabor + 2-D Gabor on MMU, `gmm` + 1-D log-Gabor on IITD and `gmm` + DCT on Interval. Amplitude mask and log-Gabor size do not apply to DCT.

| Factor | Value | Thousand | MMU | IITD | Interval |
|---|---|---:|---:|---:|---:|
| max shift | 0° | 0.9519 | 0.9583 | 0.9888 | 0.9145 |
| max shift | 8° | 0.9656 | 0.9833 | 0.9899 | 0.9938 |
| max shift | 15° | 0.9657 | 0.9861 | 0.9899 | 0.9943 |
| max shift | 25° | 0.9651 | 0.9861 | 0.9888 | 0.9929 |
| class aggregation | min | 0.9657 | 0.9861 | 0.9899 | 0.9943 |
| class aggregation | mean | 0.9526 | 0.9667 | 0.9877 | 0.9933 |
| score normalization | none | 0.9657 | 0.9861 | 0.9899 | 0.9943 |
| score normalization | Daugman | 0.9661 | 0.9861 | 0.9905 | 0.9948 |
| amplitude mask | 0 | 0.9661 | 0.9861 | 0.9905 | – |
| amplitude mask | 0.2 | 0.9661 | 0.9861 | 0.9905 | – |
| amplitude mask | 0.4 | 0.9655 | 0.9833 | 0.9888 | – |
| log-Gabor size | (20, 240) | 0.9661 | 0.9861 | 0.9905 | – |
| log-Gabor size | (32, 360) | 0.9658 | 0.9833 | 0.9882 | – |
| log-Gabor size | (64, 512) | 0.9638 | 0.9806 | 0.9877 | – |
| shift step | 0.75° | 0.9661 | 0.9861 | 0.9905 | 0.9948 |
| shift step | 1.5° | 0.9661 | 0.9861 | 0.9905 | 0.9948 |
| shift step | 3° | 0.9661 | 0.9833 | 0.9905 | 0.9948 |
| shift step | 5° | 0.9621 | 0.9778 | 0.9888 | 0.9696 |
| shift step | 7.5° | 0.9535 | 0.9611 | 0.9871 | 0.9307 |
| shift step | 15° | 0.9517 | 0.4306 | 0.0145 | 0.9141 |
| minimum valid share | 0 | 0.9661 | 0.9861 | 0.9905 | 0.9948 |
| minimum valid share | 0.05 | 0.9661 | 0.9861 | 0.9905 | 0.9948 |
| minimum valid share | 0.1 | 0.9661 | 0.9861 | 0.9905 | 0.9948 |
| minimum valid share | 0.2 | 0.9661 | 0.9861 | 0.9905 | 0.9948 |
| minimum valid share | 0.3 | 0.9661 | 0.9861 | 0.9905 | 0.9948 |
| minimum valid share | 0.5 | 0.9651 | 0.9861 | 0.9888 | 0.9910 |

![Reference ablation on Thousand](approach3_outputs/results/ablation_CASIA-Iris-Thousand.png)

- Allowing a shift of 8° or 15° beats no shift on every dataset. Without rotation compensation, rank-1 falls most on Interval, from 0.9943 to 0.9145.
- The minimum distance over an eye's gallery images beats the mean on every dataset.
- Shift steps up to 3° cost almost nothing, and 5° or more lowers rank-1. The collapse at 15° on IITD is a side effect of the grid: with a maximum shift of 8°, a 15° step tests only −8° and +7° and never the unshifted code.
- The minimum valid share has almost no effect up to 0.3, and 0.5 is slightly worse on three of the four datasets.

The same search for every segmenter:

| Dataset | Segmenter | Feature | Default rank-1 | Tuned rank-1 | Std | Default EER | Tuned EER |
|---|---|---|---:|---:|---:|---:|---:|
| Thousand | a1 | log-Gabor + 2-D Gabor + DCT | 0.8324 | 0.8641 | 0.0047 | 0.0779 | 0.0888 |
| Thousand | ido | log-Gabor + 2-D Gabor + DCT | 0.8734 | 0.8793 | 0.0082 | 0.0703 | 0.0753 |
| Thousand | canny_hough | log-Gabor + 2-D Gabor | 0.4488 | 0.5022 | 0.0026 | 0.2455 | 0.2387 |
| Thousand | gmm | log-Gabor + 2-D Gabor + DCT | 0.9657 | 0.9661 | 0.0041 | 0.0202 | 0.0210 |
| MMU | a1 | 1-D log-Gabor | 0.8917 | 0.8944 | 0.0167 | 0.0856 | 0.0677 |
| MMU | ido | log-Gabor + 2-D Gabor | 0.9861 | 0.9861 | 0.0048 | 0.0095 | 0.0081 |
| MMU | canny_hough | 1-D log-Gabor | 0.9000 | 0.9083 | 0.0318 | 0.0720 | 0.0582 |
| MMU | gmm † | log-Gabor + 2-D Gabor + DCT | 0.7278 | 0.7333 | 0.0176 | 0.1215 | 0.1205 |
| IITD | a1 | 1-D log-Gabor | 0.9899 | 0.9904 | 0.0045 | 0.0056 | 0.0052 |
| IITD | ido | log-Gabor + 2-D Gabor + DCT | 0.9844 | 0.9844 | 0.0005 | 0.0085 | 0.0085 |
| IITD | canny_hough | 1-D log-Gabor | 0.6524 | 0.7185 | 0.0159 | 0.1438 | 0.1519 |
| IITD | gmm | 1-D log-Gabor | 0.9899 | 0.9905 | 0.0018 | 0.0067 | 0.0067 |
| Interval | a1 | log-Gabor + 2-D Gabor + DCT | 0.9858 | 0.9867 | 0.0064 | 0.0075 | 0.0073 |
| Interval | ido | log-Gabor + 2-D Gabor | 0.8908 | 0.8917 | 0.0149 | 0.0721 | 0.0819 |
| Interval | canny_hough | log-Gabor + 2-D Gabor + DCT | 0.8006 | 0.8039 | 0.0138 | 0.1049 | 0.1159 |
| Interval | gmm | DCT | 0.9943 | 0.9948 | 0.0034 | 0.0029 | 0.0032 |

![Matcher settings for every segmenter on Thousand](approach3_outputs/results/ablation_matcher_CASIA-Iris-Thousand.png)

Tuning the matcher helps weak segmentations most: +0.053 for `canny_hough` and +0.032 for `a1` on Thousand, against +0.0004 for `gmm`. It does not close the gap between segmenters, and on Thousand it raises the EER of `a1` and `ido`.

## 4.6 SIFT settings

| Dataset | Segmenter | Default rank-1 | Tuned rank-1 | Std | Default EER | Tuned EER |
|---|---|---:|---:|---:|---:|---:|
| Thousand | a1 | 0.7634 | 0.8542 | 0.0048 | 0.0963 | 0.0854 |
| Thousand | ido | 0.7916 | 0.8854 | 0.0051 | 0.0844 | 0.0651 |
| Thousand | canny_hough | 0.4531 | 0.5781 | 0.0038 | 0.2005 | 0.1946 |
| Thousand | gmm | 0.8853 | 0.9596 | 0.0022 | 0.0446 | 0.0207 |
| MMU | a1 | 0.8833 | 0.9194 | 0.0213 | 0.0780 | 0.0605 |
| MMU | ido | 0.9611 | 0.9889 | 0.0136 | 0.0263 | 0.0076 |
| MMU | canny_hough | 0.9250 | 0.9583 | 0.0213 | 0.0549 | 0.0247 |
| MMU | gmm † | 0.9056 | 0.9417 | 0.0092 | 0.0580 | 0.0273 |
| IITD | a1 | 0.9944 | 0.9949 | 0.0024 | 0.0038 | 0.0027 |
| IITD | ido | 0.9916 | 0.9944 | 0.0009 | 0.0032 | 0.0027 |
| IITD | canny_hough | 0.8745 | 0.9174 | 0.0068 | 0.0685 | 0.0560 |
| IITD | gmm | 0.9961 | 0.9961 | 0.0016 | 0.0027 | 0.0023 |
| Interval | a1 | 0.9791 | 0.9891 | 0.0029 | 0.0117 | 0.0082 |
| Interval | ido | 0.9312 | 0.9634 | 0.0056 | 0.0299 | 0.0155 |
| Interval | canny_hough | 0.8908 | 0.9298 | 0.0043 | 0.0629 | 0.0426 |
| Interval | gmm | 0.9919 | 0.9962 | 0.0007 | 0.0052 | 0.0026 |

Steps of the search on Thousand with `gmm`, starting from the default settings:

| Setting | Value → rank-1 | Kept |
|---|---|---:|
| max shift | 0 → 0.8753, 8 → 0.8843, 15 → 0.8853, 25 → 0.8846 | **15** |
| neighbours per keypoint | 4 → 0.8848, 8 → 0.8852, 16 → 0.8853, 32 → 0.8853, 64 → 0.8853 | **32** |
| ratio test | 0.7 → 0.7838, 0.75 → 0.8229, 0.85 → 0.8853, 0.9 → 0.9028, 0.95 → 0.9179, 1 → 0.9329 | **1** |
| position tolerance (px) | 0 → 0.7125, 2 → 0.9226, 4 → 0.9301, 6 → 0.9329, 10 → 0.9345, 16 → 0.9344 | **10** |
| contrast threshold | 0.01 → 0.9344, 0.02 → 0.9345, 0.04 → 0.9188 | **0.02** |
| edge threshold | 5 → 0.9306, 10 → 0.9345, 20 → 0.9343 | **10** |
| sigma | 1.2 → 0.9206, 1.6 → 0.9345, 2.4 → 0.9516 | **2.4** |
| angular padding (px) | 0 → 0.9514, 16 → 0.9518, 32 → 0.9516, 64 → 0.9515 | **16** |
| maximum keypoints | 32 → 0.8984, 64 → 0.9402, 96 → 0.9518, 160 → 0.9596 | **160** |

![SIFT settings on Thousand](approach3_outputs/results/ablation_sift_CASIA-Iris-Thousand.png)

- Tuning lifts SIFT on Thousand from 0.8853 to 0.9596 with `gmm`, the largest gain of any study with this segmenter on Thousand.
- The gain comes from removing the ratio test (ratio 1.0), a larger sigma (2.4) and more keypoints (160). The number of neighbours, the edge threshold and the padding barely matter.
- 160 keypoints and sigma 2.4 are the largest values tested, so the optimum may lie beyond them.

## 4.7 Encoder settings

Each cell shows default → tuned rank-1, where "tuned" combines the best value of every setting.

| Dataset | Code | a1 | ido | canny_hough | gmm (MMU: †) |
|---|---|---:|---:|---:|---:|
| Thousand | 1-D log-Gabor | 0.8074 → 0.8306 | 0.8635 → 0.8707 | 0.4414 → 0.4841 | 0.9584 → 0.9582 |
| Thousand | 2-D Gabor | 0.8014 → 0.8418 | 0.8514 → 0.8744 | 0.3622 → 0.4549 | 0.9559 → 0.9687 |
| Thousand | DCT | 0.6812 → 0.7608 | 0.8006 → 0.8408 | 0.2529 → 0.3543 | 0.9380 → 0.9546 |
| MMU | 1-D log-Gabor | 0.8917 → 0.8944 | 0.9750 → 0.9861 | 0.9000 → 0.9167 | 0.7194 → 0.7694 |
| MMU | 2-D Gabor | 0.8667 → 0.8917 | 0.9833 → 0.9833 | 0.8667 → 0.9028 | 0.6917 → 0.7500 |
| MMU | DCT | 0.8694 → 0.8861 | 0.9528 → 0.9722 | 0.8472 → 0.8778 | 0.6500 → 0.6972 |
| IITD | 1-D log-Gabor | 0.9899 → 0.9899 | 0.9827 → 0.9850 | 0.6524 → 0.7086 | 0.9905 → 0.9916 |
| IITD | 2-D Gabor | 0.9860 → 0.9910 | 0.9782 → 0.9861 | 0.5967 → 0.6627 | 0.9871 → 0.9882 |
| IITD | DCT | 0.9688 → 0.9821 | 0.9543 → 0.9683 | 0.4969 → 0.5598 | 0.9776 → 0.9821 |
| Interval | 1-D log-Gabor | 0.9825 → 0.9824 | 0.8832 → 0.8832 | 0.7987 → 0.8091 | 0.9900 → 0.9938 |
| Interval | 2-D Gabor | 0.9834 → 0.9862 | 0.8794 → 0.8951 | 0.7470 → 0.8044 | 0.9938 → 0.9943 |
| Interval | DCT | 0.9758 → 0.9805 | 0.8595 → 0.8742 | 0.6787 → 0.7442 | 0.9948 → 0.9948 |

Sensitivity on Thousand with `gmm`:

| Setting | Code | Worst value | Best value | Range, code alone | Range, three-code fusion |
|---|---|---|---|---:|---:|
| log-Gabor wavelength | 1-D log-Gabor | 32.0 | 10.0 | 0.9363–0.9631 | 0.9659–0.9663 |
| log-Gabor sigma/f | 1-D log-Gabor | 0.8 | 0.4 | 0.8879–0.9609 | 0.9528–0.9691 |
| Gabor wavelengths | 2-D Gabor | (8.0,) | (8.0, 16.0, 32.0) | 0.7599–0.9578 | 0.9616–0.9676 |
| Gabor grid step | 2-D Gabor | (8, 8) | (4, 2) | 0.9359–0.9582 | 0.9651–0.9664 |
| Gabor sigma ratio | 2-D Gabor | 0.7 | 0.35 | 0.9193–0.9658 | 0.9646–0.9664 |
| Gabor aspect | 2-D Gabor | 1.0 | 0.4 | 0.9376–0.9608 | 0.9659–0.9661 |
| DCT band | DCT | (8, 8) | (8, 4) | 0.9081–0.9380 | 0.9650–0.9665 |
| DCT patch | DCT | (8, 4) | (24, 8) | 0.9039–0.9532 | 0.9651–0.9666 |
| DCT coefficients | DCT | (3, 4, 5, 6) | (1, 2) | 0.6572–0.9532 | 0.9647–0.9661 |

![Encoder settings on Thousand](approach3_outputs/results/ablation_encoders_CASIA-Iris-Thousand.png)

- DCT gains most from tuning on Thousand: larger patches and only the first two coefficients raise it from 0.9380 to 0.9546 with `gmm`. Coefficients 3–6 alone fall to 0.6572.
- For 2-D Gabor, a narrower sigma ratio (0.35) and three wavelengths raise rank-1 from 0.9559 to 0.9687. The 8 px wavelength alone falls to 0.7599.
- The fusion is much less sensitive than its parts. Tuning it gives the best k-fold result on Thousand, 0.9704 ± 0.0036, against 0.9661 before tuning.
- Combining the best individual values is not always better: tuned log-Gabor on Thousand with `gmm` stays at 0.9582.

## 4.8 Segmentation settings and QC filter

The best and worst single change for each segmenter, with Hamming matching. MMU with `gmm` is left out because its default and its variants come from different code versions (Section 4.3).

| Dataset | Segmenter | Default | Best change | Rank-1 | Worst change | Rank-1 |
|---|---|---:|---|---:|---|---:|
| Thousand | a1 | 0.8324 | `pupil_blur` = 1.0 | 0.8888 | `hough_param1` = 150 | 0.4821 |
| Thousand | ido | 0.8734 | `ido_dark_weight` = 0.0 | 0.9421 | `ido_dark_weight` = 1.0 | 0.3903 |
| Thousand | canny_hough | 0.4488 | `ch_blur` = 1.5 | 0.5676 | QC filter, strict | 0.3451 |
| Thousand | gmm | 0.9657 | `migrep_eps` = 1.0 | 0.9701 | `gmm_fit_images` = 50 | 0.9428 |
| MMU | a1 | 0.8917 | `specular_open` = 15 | 0.8917 | `hough_param1` = 150 | 0.6472 |
| MMU | ido | 0.9861 | `ido_grid_step` = 8 | 0.9889 | `ido_dark_weight` = 0.0 | 0.8694 |
| MMU | canny_hough | 0.9000 | `specular_open` = 1 | 0.9444 | `ch_blur` = 4.5 | 0.8583 |
| IITD | a1 | 0.9899 | `iris_blur` = 3.0 | 0.9899 | `hough_param1` = 150 | 0.9419 |
| IITD | ido | 0.9844 | `ido_grid_step` = 8 | 0.9927 | `work_width` = 480 | 0.8143 |
| IITD | canny_hough | 0.6524 | `ch_vertical` = 0.0 | 0.7811 | `canny_pct` = 90 | 0.3737 |
| IITD | gmm | 0.9899 | `gmm_threshold` = 0.7 | 0.9944 | `gmm_components` = 2 | 0.9760 |
| Interval | a1 | 0.9858 | `specular_open` = 15 | 0.9929 | `pupil_blur` = 3.0 | 0.9706 |
| Interval | ido | 0.8908 | `specular_open` = 15 | 0.9672 | `ido_grid_step` = 2 | 0.7262 |
| Interval | canny_hough | 0.8006 | `canny_pct` = 70 | 0.8452 | `canny_pct` = 90 | 0.4865 |
| Interval | gmm | 0.9943 | `work_width` = 240 | 0.9948 | `iris_ratio` = (2.0, 4.0) | 0.9858 |

![Segmentation settings on Thousand](approach3_outputs/results/ablation_segmentation_CASIA-Iris-Thousand.png)

- `gmm` is the most stable segmenter: on Thousand every change stays between 0.9428 and 0.9701.
- `ido` depends strongly on its settings, and the best value changes with the dataset. Removing the dark-interior term (`ido_dark_weight` = 0) raises Thousand from 0.8734 to 0.9421 but lowers MMU from 0.9861 to 0.8694 and IITD from 0.9844 to 0.9354.
- `a1` prefers less pupil blur on Thousand: sigma 1.0 raises it from 0.8324 to 0.8888.
- On Thousand, IITD and Interval, `canny_hough` with its best setting stays below the default of every other segmenter.

Removing gallery images that fail QC, for the reference configuration of each dataset:

| Gallery filter | Thousand (gmm) | MMU (ido) | IITD (gmm) | Interval (gmm) |
|---|---:|---:|---:|---:|
| No filter (default) | 0.9657 | 0.9861 | 0.9899 | 0.9943 |
| Drop failures, default thresholds | 0.9593 | 0.9722 | 0.9877 | 0.9934 |
| Drop failures, relaxed | 0.9619 | 0.9722 | 0.9883 | 0.9924 |
| Drop failures, strict | 0.9526 | 0.9722 | 0.9877 | 0.9924 |

Filtering the gallery lowers rank-1 on all four datasets. Images that fail QC still help as gallery images, so all of them are kept.

## 4.9 Normalization, CLAHE and noise masks

Mean k-fold rank-1 on the reference segmenter of each dataset, with its Hamming feature and with SIFT:

| Setting | Value | Thousand Hamming | Thousand SIFT | MMU Hamming | MMU SIFT | IITD Hamming | IITD SIFT | Interval Hamming | Interval SIFT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | CLAHE, all masks | 0.9657 | 0.8853 | 0.9861 | 0.9611 | 0.9899 | 0.9961 | 0.9943 | 0.9919 |
| strip size | (32, 256) | 0.9603 | 0.9068 | 0.9778 | 0.9778 | 0.9894 | 0.9960 | 0.9896 | 0.9943 |
| strip size | (32, 512) | 0.9635 | 0.8629 | 0.9778 | 0.9611 | 0.9888 | 0.9938 | 0.9915 | 0.9938 |
| strip size | (64, 256) | 0.9596 | 0.8922 | 0.9778 | 0.9694 | 0.9882 | 0.9944 | 0.9929 | 0.9953 |
| strip size | (128, 512) | 0.9650 | 0.8629 | 0.9778 | 0.9611 | 0.9899 | 0.9927 | 0.9948 | 0.9877 |
| radial range | (0.0, 1.0) | 0.9679 | 0.9092 | 0.9806 | 0.9778 | 0.9905 | 0.9955 | 0.9938 | 0.9972 |
| radial range | (0.2, 0.85) | 0.9603 | 0.8436 | 0.9778 | 0.9500 | 0.9882 | 0.9938 | 0.9943 | 0.9777 |
| radial range | (0.05, 0.75) | 0.9701 | 0.8448 | 0.9778 | 0.9556 | 0.9899 | 0.9961 | 0.9943 | 0.9948 |
| enhancement | none | 0.9692 | 0.8288 | 0.9833 | 0.9444 | 0.9910 | 0.9955 | 0.9948 | 0.9919 |
| enhancement | hist | 0.9699 | 0.8884 | 0.9861 | 0.9861 | 0.9899 | 0.9949 | 0.9934 | 0.9948 |
| CLAHE clip | 1.0 | 0.9654 | 0.8828 | 0.9778 | 0.9667 | 0.9905 | 0.9955 | 0.9943 | 0.9938 |
| CLAHE clip | 4.0 | 0.9659 | 0.8826 | 0.9778 | 0.9694 | 0.9905 | 0.9955 | 0.9933 | 0.9910 |
| CLAHE clip | 8.0 | 0.9663 | 0.9010 | 0.9806 | 0.9778 | 0.9894 | 0.9955 | 0.9943 | 0.9953 |
| CLAHE tiles | (8, 2) | 0.9676 | 0.9098 | 0.9806 | 0.9750 | 0.9905 | 0.9949 | 0.9943 | 0.9943 |
| CLAHE tiles | (8, 8) | 0.9677 | 0.8818 | 0.9833 | 0.9667 | 0.9899 | 0.9955 | 0.9943 | 0.9905 |
| CLAHE tiles | (32, 8) | 0.9631 | 0.8103 | 0.9806 | 0.9361 | 0.9877 | 0.9944 | 0.9952 | 0.9914 |
| specular mask | off | 0.9658 | 0.8848 | 0.9833 | 0.9611 | 0.9894 | 0.9949 | 0.9948 | 0.9905 |
| eyelash mask | off | 0.9654 | 0.8865 | 0.9806 | 0.9611 | 0.9883 | 0.9955 | 0.9948 | 0.9919 |
| eyelid mask | off | 0.9642 | 0.9052 | 0.9750 | 0.9500 | 0.9894 | 0.9960 | 0.9943 | 0.9715 |
| all noise masks | off | 0.9652 | 0.9050 | 0.9750 | 0.9417 | 0.9882 | 0.9949 | 0.9948 | 0.9663 |
| specular threshold | 210 | 0.9648 | 0.8859 | 0.9833 | 0.9611 | 0.9899 | 0.9961 | 0.9900 | 0.9910 |
| specular threshold | 250 | 0.9658 | 0.8849 | 0.9833 | 0.9611 | 0.9899 | 0.9961 | 0.9948 | 0.9915 |
| specular dilation | 1 | 0.9641 | 0.8856 | 0.9861 | 0.9611 | 0.9894 | 0.9961 | 0.9948 | 0.9910 |
| specular dilation | 9 | 0.9654 | 0.8859 | 0.9833 | 0.9611 | 0.9899 | 0.9961 | 0.9938 | 0.9919 |
| eyelash ratio | 0.25 | 0.9656 | 0.8867 | 0.9806 | 0.9611 | 0.9899 | 0.9949 | 0.9943 | 0.9919 |
| eyelash ratio | 0.55 | 0.9679 | 0.8837 | 0.9833 | 0.9611 | 0.9894 | 0.9944 | 0.9943 | 0.9943 |
| eyelash dilation | 1 | 0.9656 | 0.8852 | 0.9833 | 0.9611 | 0.9899 | 0.9966 | 0.9948 | 0.9915 |
| eyelash dilation | 7 | 0.9661 | 0.8857 | 0.9861 | 0.9611 | 0.9888 | 0.9961 | 0.9943 | 0.9924 |
| excluded sectors | upper 240–300 | 0.9657 | 0.8923 | 0.9778 | 0.9667 | 0.9888 | 0.9960 | 0.9938 | 0.9877 |
| excluded sectors | upper 210–330 | 0.9648 | 0.8745 | 0.9778 | 0.9667 | 0.9894 | 0.9955 | 0.9938 | 0.9934 |
| excluded sectors | upper and lower | 0.9580 | 0.8743 | 0.9750 | 0.9583 | 0.9877 | 0.9938 | 0.9938 | 0.9910 |

![Normalization settings on Thousand](approach3_outputs/results/ablation_normalization_CASIA-Iris-Thousand.png)

- Hamming matching is robust: on Thousand it stays between 0.9580 and 0.9701, with the best value at radial range 0.05–0.75.
- CLAHE is not needed for the Hamming codes. Turning it off gives 0.9692 on Thousand against 0.9657 with it. SIFT does need enhancement there: without it, rank-1 falls from 0.8853 to 0.8288.
- Removing all noise masks costs the Hamming codes little (0.9652 on Thousand). For SIFT the effect depends on the dataset: +0.020 on Thousand, but −0.026 on Interval and −0.019 on MMU.
- Excluding both upper and lower sectors removes useful texture and lowers Hamming rank-1 on all four datasets.
- The full radial range 0–1 with SIFT gives the best k-fold result on Interval, 0.9972.

## 4.10 CNN path (paper 9)

The CNN is trained from scratch on the strips of each segmenter, with batch size 8, at most 80 epochs, and the same settings everywhere. The test column uses one model retrained on all training images.

| Dataset | Segmenter | Rank-1 of each fold | k-fold rank-1 | k-fold EER | Test rank-1 | Test EER |
|---|---|---|---:|---:|---:|---:|
| Thousand | a1 | 0.825, 0.001, 0.752, 0.812 | 0.5974 ± 0.3454 | 0.1775 | 0.7845 | 0.0760 |
| Thousand | ido | 0.765, 0.848, 0.759, 0.764 | 0.7842 ± 0.0368 | 0.0616 | 0.8485 | 0.0531 |
| Thousand | canny_hough | 0.357, 0.369, 0.364, 0.001 | 0.2730 ± 0.1570 | 0.2144 | 0.4978 | 0.1050 |
| Thousand | gmm | 0.860, 0.940, 0.874, 0.888 | 0.8904 ± 0.0303 | 0.0255 | 0.8802 | 0.0232 |
| MMU | a1 | 0.411, 0.078, 0.322, 0.367 | 0.2944 ± 0.1290 | 0.2348 | 0.1444 | 0.2982 |
| MMU | ido | 0.044, 0.278, 0.244, 0.100 | 0.1667 ± 0.0972 | 0.2813 | 0.1667 | 0.1941 |
| MMU | canny_hough | 0.089, 0.222, 0.133, 0.067 | 0.1278 ± 0.0596 | 0.3039 | 0.0667 | 0.3163 |
| MMU | gmm † | 0.067, 0.322, 0.322, 0.200 | 0.2278 ± 0.1056 | 0.2743 | 0.2667 | 0.1731 |
| IITD | a1 | 0.876, 0.899, 0.823 | 0.8660 ± 0.0316 | 0.0337 | 0.9665 | 0.0160 |
| IITD | ido | 0.015, 0.833, 0.835 | 0.5612 ± 0.3862 | 0.1411 | 0.9665 | 0.0206 |
| IITD | canny_hough | 0.412, 0.474, 0.019 | 0.3016 ± 0.2015 | 0.2154 | 0.6987 | 0.0900 |
| IITD | gmm | 0.891, 0.895, 0.230 | 0.6721 ± 0.3127 | 0.0732 | 0.9710 | 0.0114 |
| Interval | a1 | 0.851, 0.826, 0.836 | 0.8377 ± 0.0103 | 0.0492 | 0.9644 | 0.0308 |
| Interval | ido | 0.741, 0.737, 0.719 | 0.7323 ± 0.0098 | 0.0855 | 0.8775 | 0.0525 |
| Interval | canny_hough | 0.614, 0.643, 0.659 | 0.6383 ± 0.0186 | 0.1091 | 0.7973 | 0.0727 |
| Interval | gmm | 0.916, 0.891, 0.900 | 0.9023 ± 0.0101 | 0.0377 | 0.9866 | 0.0158 |

![CNN validation curves on Thousand](approach3_outputs/results/cnn_curves_CASIA-Iris-Thousand_e0b141399b.png)

- The CNN is below the best Hamming or SIFT result on every dataset. Its best test results are 0.8802 on Thousand, 0.9710 on IITD and 0.9866 on Interval, all with `gmm`.
- **Some folds failed to train.** Thousand `a1` fold 1 and `canny_hough` fold 3, and IITD `ido` fold 0 and `canny_hough` fold 2, stopped after 21–33 epochs at rank-1 below 0.02. IITD `gmm` fold 2 only reached 0.230. Rank-1 rises very slowly during the first 20 epochs of every run. The first four folds were stopped early, and in four of the five the learning rate was cut by epoch 20, so the training schedule probably reacted before learning took off. These folds pull the means down and explain the large standard deviations. The k-fold ranking of segmenters is therefore unreliable where a fold failed.
- Many of the other runs had their best epoch at 76–80 of 80, so longer training could still improve them.
- **On MMU the current settings do not work.** With batch size 8, all segmenters stay below 0.30 in k-fold. An earlier run with batch size 64 on `ido` strips reached 0.7500 ± 0.0434 in k-fold and 0.8667 on the test set. MMU has only 3 training images per eye in each fold.
- Test scores are often well above the k-fold means. The final model trains on more images per eye, and the k-fold means include the failed folds.

## 4.11 Summary of the k-fold studies

Best configuration found by each study. Settings are tuned within a study, not across studies.

| Study | Thousand | MMU | IITD | Interval |
|---|---|---|---|---|
| Segmenter × feature | 0.9657 (gmm + log-Gabor + 2-D Gabor + DCT) | 0.9861 (ido + log-Gabor + 2-D Gabor) | 0.9961 (gmm + SIFT) | 0.9943 (gmm + 2-D Gabor + DCT) |
| Reference ablation | 0.9661 (gmm + log-Gabor + 2-D Gabor + DCT) | 0.9861 (ido + log-Gabor + 2-D Gabor) | 0.9905 (gmm + 1-D log-Gabor) | 0.9948 (gmm + DCT) |
| Matcher, every segmenter | 0.9661 (gmm + log-Gabor + 2-D Gabor + DCT) | 0.9861 (ido + log-Gabor + 2-D Gabor) | 0.9905 (gmm + 1-D log-Gabor) | 0.9948 (gmm + DCT) |
| SIFT | 0.9596 (gmm + SIFT) | 0.9889 (ido + SIFT) | 0.9961 (gmm + SIFT) | 0.9962 (gmm + SIFT) |
| Encoders | 0.9704 (gmm + log-Gabor + 2-D Gabor + DCT) | 0.9889 (ido + log-Gabor + 2-D Gabor) | 0.9916 (gmm + 1-D log-Gabor) | 0.9948 (gmm + DCT) |
| Segmentation and QC | 0.9701 (gmm + log-Gabor + 2-D Gabor + DCT) | 0.9889 (ido + log-Gabor + 2-D Gabor) | 0.9972 (gmm + SIFT) | 0.9948 (gmm + DCT) |
| Normalization | 0.9701 (gmm + log-Gabor + 2-D Gabor + DCT) | 0.9861 (ido + log-Gabor + 2-D Gabor) | 0.9966 (gmm + SIFT) | 0.9972 (gmm + SIFT) |

On the best segmenter, the extra studies add little beyond the default grid: +0.005 on Thousand, +0.003 on MMU and Interval, and +0.001 on IITD.

## 4.12 Test results

The configuration with the best k-fold rank-1 on each dataset, evaluated on its test set:

| Dataset | Eyes | Selected by k-fold | k-fold rank-1 | Test rank-1 [95% CI] | Test EER | Errors |
|---|---:|---|---:|---:|---:|---:|
| CASIA-Iris-Thousand | 2,000 | gmm + log-Gabor + 2-D Gabor + DCT (encoder study) | 0.9704 | **0.9795** [0.9746, 0.9835] | 0.0130 | 82 / 4,000 |
| MMU | 90 | ido + log-Gabor + 2-D Gabor (encoder study) | 0.9889 | **0.9889** [0.9397, 0.9980] | 0.0057 | 1 / 90 |
| IITD | 435 | gmm + SIFT (segmentation study) | 0.9972 | **0.9978** [0.9875, 0.9996] | 0.0000 | 1 / 448 |
| CASIA-Iris-Interval | 349 | gmm + SIFT (normalization study) | 0.9972 | **1.0000** [0.9915, 1.0000] | 0.0000 | 0 / 449 |

The selected settings are: tuned encoders for the three-code fusion (Thousand), Gabor wavelengths 8 and 16 px (MMU), a pupil GMM trained on up to 300 images (IITD), and the full radial range (Interval).

### CASIA-Iris-Thousand

| Configuration | Test rank-1 [95% CI] | Rank-5 | EER | TAR@FAR=1% | d′ |
|---|---:|---:|---:|---:|---:|
| **gmm + log-Gabor + 2-D Gabor + DCT (encoder study)** | 0.9795 [0.9746, 0.9835] | 0.9858 | 0.0130 | 0.9862 | 3.71 |
| gmm + log-Gabor + 2-D Gabor + DCT (segmentation study) | 0.9778 [0.9727, 0.9819] | 0.9832 | 0.0145 | 0.9850 | 4.16 |
| gmm + log-Gabor + 2-D Gabor + DCT (normalization study) | 0.9775 [0.9724, 0.9817] | 0.9815 | 0.0131 | 0.9852 | 4.21 |
| gmm + log-Gabor + 2-D Gabor + DCT (matcher study) | 0.9765 [0.9713, 0.9808] | 0.9810 | 0.0152 | 0.9840 | 4.00 |
| gmm + log-Gabor + 2-D Gabor + DCT (reference ablation) | 0.9765 [0.9713, 0.9808] | 0.9808 | 0.0152 | 0.9840 | 4.00 |
| gmm + log-Gabor + 2-D Gabor + DCT | 0.9758 [0.9705, 0.9801] | 0.9802 | 0.0137 | 0.9852 | 4.03 |
| gmm + log-Gabor + 2-D Gabor | 0.9748 [0.9694, 0.9792] | 0.9790 | 0.0159 | 0.9832 | 4.34 |
| gmm + SIFT (SIFT study) | 0.9735 [0.9680, 0.9780] | 0.9815 | 0.0124 | 0.9872 | 2.09 |
| gmm + log-Gabor + DCT | 0.9728 [0.9672, 0.9774] | 0.9800 | 0.0139 | 0.9848 | 3.84 |
| gmm + 2-D Gabor + DCT | 0.9700 [0.9642, 0.9749] | 0.9765 | 0.0171 | 0.9800 | 3.67 |
| gmm + 1-D log-Gabor | 0.9675 [0.9615, 0.9726] | 0.9772 | 0.0155 | 0.9840 | 4.38 |
| gmm + 2-D Gabor | 0.9625 [0.9562, 0.9680] | 0.9715 | 0.0208 | 0.9770 | 4.12 |
| gmm + DCT | 0.9520 [0.9449, 0.9582] | 0.9668 | 0.0218 | 0.9745 | 2.68 |
| gmm + SIFT | 0.9150 [0.9060, 0.9232] | 0.9322 | 0.0363 | 0.9378 | 1.48 |
| ido + log-Gabor + 2-D Gabor + DCT | 0.8895 [0.8794, 0.8988] | 0.9065 | 0.0591 | 0.9200 | 2.91 |
| gmm + CNN (paper 9) | 0.8802 [0.8698, 0.8899] | 0.9632 | 0.0232 | 0.9590 | 4.15 |
| a1 + log-Gabor + 2-D Gabor + DCT | 0.8495 [0.8381, 0.8602] | 0.8770 | 0.0721 | 0.8952 | 2.67 |
| ido + CNN (paper 9) | 0.8485 [0.8371, 0.8593] | 0.9208 | 0.0531 | 0.9048 | 3.47 |
| a1 + CNN (paper 9) | 0.7845 [0.7715, 0.7970] | 0.8715 | 0.0760 | 0.8495 | 3.03 |
| canny_hough + SIFT | 0.5248 [0.5093, 0.5402] | 0.5585 | 0.1725 | 0.5822 | 0.64 |
| canny_hough + CNN (paper 9) | 0.4978 [0.4823, 0.5132] | 0.6672 | 0.1050 | 0.6842 | 2.27 |

![Approach 3 curves on Thousand](approach3_outputs/results/curves_CASIA-Iris-Thousand_e0b141399b.png)

- The selected configuration has the best rank-1 of the table, 0.9795, against 0.9758 with default settings. The confidence intervals overlap, so the gain is small.
- Tuned SIFT rises from 0.9150 to 0.9735 and has the lowest EER, 0.0124.

### MMU

| Configuration | Test rank-1 [95% CI] | Rank-5 | EER | TAR@FAR=1% | d′ |
|---|---:|---:|---:|---:|---:|
| ido + SIFT (SIFT study) | 1.0000 [0.9591, 1.0000] | 1.0000 | 0.0000 | 1.0000 | 3.19 |
| ido + 1-D log-Gabor | 0.9889 [0.9397, 0.9980] | 1.0000 | 0.0057 | 0.9889 | 4.94 |
| ido + 2-D Gabor | 0.9889 [0.9397, 0.9980] | 0.9889 | 0.0070 | 0.9889 | 4.53 |
| ido + log-Gabor + 2-D Gabor | 0.9889 [0.9397, 0.9980] | 1.0000 | 0.0056 | 0.9889 | 4.83 |
| ido + log-Gabor + 2-D Gabor (reference ablation) | 0.9889 [0.9397, 0.9980] | 0.9889 | 0.0057 | 0.9889 | 4.75 |
| ido + log-Gabor + 2-D Gabor (normalization study) | 0.9889 [0.9397, 0.9980] | 0.9889 | 0.0057 | 0.9889 | 5.21 |
| ido + log-Gabor + DCT | 0.9889 [0.9397, 0.9980] | 1.0000 | 0.0057 | 0.9889 | 4.46 |
| ido + log-Gabor + 2-D Gabor + DCT | 0.9889 [0.9397, 0.9980] | 1.0000 | 0.0057 | 0.9889 | 4.57 |
| ido + 2-D Gabor + DCT | 0.9889 [0.9397, 0.9980] | 0.9889 | 0.0070 | 0.9889 | 4.18 |
| **ido + log-Gabor + 2-D Gabor (encoder study)** | 0.9889 [0.9397, 0.9980] | 1.0000 | 0.0057 | 0.9889 | 4.40 |
| ido + log-Gabor + 2-D Gabor (segmentation study) | 0.9889 [0.9397, 0.9980] | 0.9889 | 0.0056 | 0.9889 | 4.67 |
| ido + log-Gabor + 2-D Gabor (matcher study) | 0.9889 [0.9397, 0.9980] | 0.9889 | 0.0057 | 0.9889 | 4.75 |
| ido + DCT | 0.9778 [0.9226, 0.9939] | 0.9778 | 0.0240 | 0.9667 | 3.22 |
| ido + SIFT | 0.9778 [0.9226, 0.9939] | 0.9889 | 0.0082 | 0.9889 | 2.25 |
| gmm + SIFT † | 0.9667 [0.9065, 0.9886] | 0.9889 | 0.0126 | 0.9778 | 2.01 |
| a1 + 1-D log-Gabor | 0.9222 [0.8481, 0.9618] | 0.9556 | 0.0411 | 0.9556 | 3.97 |
| canny_hough + SIFT | 0.9000 [0.8208, 0.9465] | 0.9222 | 0.0585 | 0.9111 | 1.79 |
| gmm + CNN (paper 9) † | 0.2667 [0.1862, 0.3662] | 0.6111 | 0.1731 | 0.2111 | 1.85 |
| ido + CNN (paper 9) | 0.1667 [0.1037, 0.2569] | 0.4667 | 0.1941 | 0.1222 | 1.49 |
| a1 + CNN (paper 9) | 0.1444 [0.0864, 0.2316] | 0.4000 | 0.2982 | 0.1111 | 0.97 |
| canny_hough + CNN (paper 9) | 0.0667 [0.0309, 0.1379] | 0.2778 | 0.3163 | 0.1111 | 0.95 |

MMU has only 90 test probes, so one probe is worth 0.011 and most `ido` configurations tie at 0.9889. Tuned SIFT makes no error, but k-fold ranked it just behind the selected configuration: equal rank-1 with a slightly higher EER.

### IITD

| Configuration | Test rank-1 [95% CI] | Rank-5 | EER | TAR@FAR=1% | d′ |
|---|---:|---:|---:|---:|---:|
| gmm + SIFT | 1.0000 [0.9915, 1.0000] | 1.0000 | 0.0000 | 1.0000 | 4.78 |
| gmm + SIFT (SIFT study) | 1.0000 [0.9915, 1.0000] | 1.0000 | 0.0000 | 1.0000 | 4.63 |
| gmm + SIFT (normalization study) | 1.0000 [0.9915, 1.0000] | 1.0000 | 0.0000 | 1.0000 | 5.01 |
| ido + SIFT | 1.0000 [0.9915, 1.0000] | 1.0000 | 0.0005 | 1.0000 | 4.83 |
| gmm + 1-D log-Gabor (reference ablation) | 0.9978 [0.9875, 0.9996] | 0.9978 | 0.0013 | 0.9978 | 9.64 |
| **gmm + SIFT (segmentation study)** | 0.9978 [0.9875, 0.9996] | 1.0000 | 0.0000 | 1.0000 | 4.91 |
| gmm + 1-D log-Gabor (encoder study) | 0.9978 [0.9875, 0.9996] | 0.9978 | 0.0013 | 0.9978 | 9.30 |
| gmm + log-Gabor + 2-D Gabor | 0.9978 [0.9875, 0.9996] | 0.9978 | 0.0013 | 0.9978 | 9.24 |
| gmm + 1-D log-Gabor | 0.9978 [0.9875, 0.9996] | 0.9978 | 0.0012 | 0.9978 | 8.93 |
| a1 + SIFT | 0.9978 [0.9875, 0.9996] | 1.0000 | 0.0001 | 1.0000 | 4.78 |
| gmm + 1-D log-Gabor (matcher study) | 0.9978 [0.9875, 0.9996] | 0.9978 | 0.0013 | 0.9978 | 9.64 |
| gmm + log-Gabor + 2-D Gabor + DCT | 0.9955 [0.9839, 0.9988] | 0.9978 | 0.0012 | 0.9978 | 8.11 |
| gmm + log-Gabor + DCT | 0.9955 [0.9839, 0.9988] | 0.9978 | 0.0012 | 0.9978 | 7.38 |
| gmm + 2-D Gabor + DCT | 0.9933 [0.9805, 0.9977] | 0.9978 | 0.0015 | 0.9978 | 7.44 |
| gmm + 2-D Gabor | 0.9911 [0.9773, 0.9965] | 0.9955 | 0.0032 | 0.9955 | 9.21 |
| gmm + DCT | 0.9911 [0.9773, 0.9965] | 0.9911 | 0.0079 | 0.9933 | 5.41 |
| gmm + CNN (paper 9) | 0.9710 [0.9510, 0.9830] | 0.9911 | 0.0114 | 0.9844 | 4.55 |
| ido + CNN (paper 9) | 0.9665 [0.9455, 0.9796] | 0.9955 | 0.0206 | 0.9263 | 4.01 |
| a1 + CNN (paper 9) | 0.9665 [0.9455, 0.9796] | 1.0000 | 0.0160 | 0.9732 | 4.38 |
| canny_hough + SIFT | 0.9397 [0.9137, 0.9583] | 0.9621 | 0.0217 | 0.9665 | 1.85 |
| canny_hough + CNN (paper 9) | 0.6987 [0.6546, 0.7393] | 0.8304 | 0.0900 | 0.6987 | 2.60 |

### CASIA-Iris-Interval

| Configuration | Test rank-1 [95% CI] | Rank-5 | EER | TAR@FAR=1% | d′ |
|---|---:|---:|---:|---:|---:|
| **gmm + SIFT (normalization study)** | 1.0000 [0.9915, 1.0000] | 1.0000 | 0.0000 | 1.0000 | 3.31 |
| gmm + log-Gabor + 2-D Gabor | 0.9978 [0.9875, 0.9996] | 0.9978 | 0.0011 | 0.9978 | 7.36 |
| gmm + SIFT | 0.9978 [0.9875, 0.9996] | 1.0000 | 0.0002 | 1.0000 | 2.69 |
| gmm + 2-D Gabor + DCT | 0.9978 [0.9875, 0.9996] | 0.9978 | 0.0011 | 0.9978 | 6.52 |
| gmm + 2-D Gabor | 0.9978 [0.9875, 0.9996] | 0.9978 | 0.0011 | 0.9978 | 7.15 |
| gmm + SIFT (SIFT study) | 0.9978 [0.9875, 0.9996] | 1.0000 | 0.0001 | 1.0000 | 3.08 |
| gmm + DCT (encoder study) | 0.9978 [0.9875, 0.9996] | 0.9978 | 0.0013 | 0.9978 | 5.60 |
| gmm + log-Gabor + 2-D Gabor + DCT | 0.9978 [0.9875, 0.9996] | 0.9978 | 0.0011 | 0.9978 | 6.90 |
| gmm + DCT (reference ablation) | 0.9955 [0.9839, 0.9988] | 0.9978 | 0.0022 | 0.9955 | 5.12 |
| gmm + DCT | 0.9955 [0.9839, 0.9988] | 0.9978 | 0.0022 | 0.9955 | 5.17 |
| gmm + 1-D log-Gabor | 0.9955 [0.9839, 0.9988] | 0.9978 | 0.0012 | 0.9978 | 7.05 |
| gmm + DCT (matcher study) | 0.9955 [0.9839, 0.9988] | 0.9978 | 0.0022 | 0.9955 | 5.12 |
| gmm + log-Gabor + DCT | 0.9955 [0.9839, 0.9988] | 0.9978 | 0.0012 | 0.9978 | 6.46 |
| a1 + log-Gabor + 2-D Gabor + DCT | 0.9889 [0.9742, 0.9952] | 0.9889 | 0.0084 | 0.9911 | 5.49 |
| gmm + DCT (segmentation study) | 0.9889 [0.9742, 0.9952] | 0.9911 | 0.0074 | 0.9911 | 4.82 |
| gmm + CNN (paper 9) | 0.9866 [0.9712, 0.9939] | 1.0000 | 0.0158 | 0.9777 | 4.63 |
| a1 + CNN (paper 9) | 0.9644 [0.9429, 0.9779] | 0.9889 | 0.0308 | 0.9332 | 3.80 |
| ido + SIFT | 0.9577 [0.9349, 0.9727] | 0.9710 | 0.0256 | 0.9710 | 2.28 |
| canny_hough + SIFT | 0.9220 [0.8935, 0.9434] | 0.9465 | 0.0494 | 0.9376 | 1.77 |
| ido + CNN (paper 9) | 0.8775 [0.8439, 0.9047] | 0.9465 | 0.0525 | 0.8619 | 3.30 |
| canny_hough + CNN (paper 9) | 0.7973 [0.7577, 0.8319] | 0.9020 | 0.0727 | 0.7840 | 2.84 |

On IITD and Interval, the top configurations are separated by 0 to 2 errors out of about 450 probes, so their order is not meaningful.

### Errors and QC

| Dataset | Rank-1, probes that pass QC (errors / probes) | Rank-1, probes that fail QC (errors / probes) |
|---|---:|---:|
| CASIA-Iris-Thousand | 0.9885 (44 / 3,841) | 0.7610 (38 / 159) |
| MMU | 1.0000 (0 / 87) | 0.6667 (1 / 3) |
| IITD | 0.9976 (1 / 414) | 1.0000 (0 / 34) |
| CASIA-Iris-Interval | 1.0000 (0 / 421) | 1.0000 (0 / 28) |

![Approach 3 errors on Thousand](approach3_outputs/results/errors_CASIA-Iris-Thousand_e0b141399b.png)

*Six misidentified Thousand probes: the probe strip, the predicted eye and the true eye.*

On Thousand, 82 of 4,000 probes are misidentified. The 159 probes that fail QC are 4% of the probes but cause 38 of the 82 errors. Several of the strips shown contain eyelid or skin instead of iris, which points to segmentation as a main remaining weakness.

## 4.13 Comparison with the papers

The papers use different datasets, splits and metrics, so these rows are context rather than a direct reproduction.

| Paper | Pipeline | Reported | This notebook |
|---|---|---|---|
| 1. Aiyeniko et al. | IDO + rubber sheet + 1-D log-Gabor + 2-D Gabor fusion + Hamming | Accuracy 97.22% (CASIA, fusion) | k-fold rank-1: Thousand 87.25%, Interval 89.08%, IITD 98.38%; MMU test 98.89% |
| 1. Aiyeniko et al. | IDO + rubber sheet + SIFT | lowest FAR of the four features (CASIA) | Thousand k-fold 79.16%; test: Interval 95.77%, IITD 100.00%, MMU 97.78% (tuned SIFT: 100.00%) |
| 9. Farouk et al. | Canny + Hough + log-Gabor template + Hamming | HD 94.88% (CASIA-Interval) | k-fold rank-1: Interval 79.87%, Thousand 44.14%, IITD 65.24%, MMU 90.00% |
| 9. Farouk et al. | Canny + Hough + CNN | CNN 91.56% / 96.56% / 98.01% (Interval / IITD / MMU) | test rank-1 with `canny_hough`: 79.73% / 69.87% / 6.67%; with `gmm`: 98.66% / 97.10% / 26.67% † |
| 15. Li et al. | Faster R-CNN + GMM pupil + MIGREP limbus | both boundaries q ≥ 0.9: 95.49% (Thousand) | both q ≥ 0.9: 1.46% on I-SOCIAL-DB |

- With the paper 9 segmentation, the CNN stays below the reported accuracy on all three datasets. With `gmm` strips it reaches a higher figure than the reported one on Interval and IITD, on a different protocol.
- The low MMU CNN results come from the training problem described in Section 4.10.

---

# Part 5: Comparison of the three approaches

| | Approach 1 | Approach 2 | Approach 3 |
|---|---|---|---|
| Who decides identity | separate ML classifier on frozen CNN features | the network's own output | Hamming distance, SIFT voting, or CNN softmax |
| Evaluation set | Thousand, 2,000 eyes | IITD, 100 eyes (test); full IITD and Thousand (k-fold) | Thousand, MMU, IITD and Interval (k-fold and test) |
| Best Thousand test rank-1 | 0.821 (DenseNet-121 + MLP) | test set not evaluated | **0.9795** (GMM + fused codes, tuned encoders) |
| Best Thousand test EER | 0.039 | test set not evaluated | **0.0130** (same configuration) |
| Thousand k-fold rank-1 | 0.7749 (DenseNet-121 + MLP, final configuration); 0.7989 (tuned MLP) | 0.8496 (ResNet-50 + softmax) | **0.9704** (GMM + fused codes) |
| IITD k-fold rank-1, 435 eyes | 0.9877 (DenseNet-121 + LDA) | 0.9860 (ResNet-50 + ArcFace) | **0.9972** (GMM + SIFT) |
| Interval k-fold rank-1, 349 eyes | 0.9625 (DenseNet-121 + LDA) | not run | **0.9972** (GMM + SIFT) |
| MMU k-fold rank-1, 90 eyes | 0.8833 (DenseNet-121 + LDA) | not run | **0.9889** (IDO + fused codes) |
| Main gain found | DenseNet-121, whitened PCA, MLP; the same backbone is also best on IITD, MMU and Interval k-fold | ImageNet pretraining and full fine-tuning; ArcFace on IITD, softmax on Thousand; whole-eye input on IITD | GMM segmentation, code fusion, and SIFT tuning |

- On the shared Thousand split, classical iris codes after GMM segmentation outperform frozen CNN features with a learned classifier.
- On the shared Thousand training folds, Approach 2 with softmax reaches k-fold rank-1 0.8496, between Approach 1 (0.7749) and Approach 3 (0.9704).
- On all 435 IITD eyes, Approach 2 with ArcFace reaches k-fold rank-1 0.9860, close to the best Approach 1 result, 0.9877 (DenseNet-121 + LDA). Approach 3 reaches 0.9972 on the same folds.
- Approach 3 has the best k-fold rank-1 on all four near-infrared datasets. It also compared more than 800 configurations per dataset, which favours its best k-fold score. On Thousand, the only dataset where Approaches 1 and 3 both have test results, the test set confirms its lead.

# Part 6: Limitations

- **Segmentation:** in Approach 1, probes that fail QC reach MLP rank-1 0.336, against 0.885 for probes that pass. In Approach 3, the same gap for the best Thousand configuration is 0.761 against 0.989.
- **Segmentation ground truth:** only I-SOCIAL-DB has it, and it is visible light. QC on the near-infrared sets is a heuristic.
- **Different evaluation sets:** the Approach 2 test results use 100 IITD eyes and 100 probes. On Thousand, Approach 2 has only k-fold results, so it is compared with the other approaches on k-fold.
- **MMU GMM segmentation:** the MMU `gmm` boundaries in Approach 3 are wrong and come from an older code version (Section 4.3). They must be recomputed and corrected before drawing conclusions about GMM on MMU.
- **CNN training in Approach 3:** several folds stopped before learning, and the MMU CNN does not train with the current settings (Section 4.10).
- **Many configurations:** Approach 3 compared more than 800 configurations per dataset on the same folds, so its best k-fold scores are slightly optimistic.
- **Single split:** all numbers come from one seeded split.
- **Closed-set only:** open-set rejection of unknown eyes is not evaluated.
- **Paper comparison:** published figures use other datasets and metrics.

# Files

| File | Content |
|---|---|
| `phase1_outputs/image_catalog.csv` | One row per image (28,615 rows) |
| `phase1_outputs/*.csv`, `*.png` | Inventory, class balance, photometry, I-SOCIAL-DB checks and figures |
| `approach1_outputs/results/backbone_comparison_CASIA-Iris-Thousand.csv` | Backbone × classifier k-fold results |
| `approach1_outputs/results/ablation_CASIA-Iris-Thousand.csv`, `ablation_mlp_CASIA-Iris-Thousand.csv`, `ablation_extra_CASIA-Iris-Thousand.csv`, `ablation_preprocess_CASIA-Iris-Thousand.csv`, `tuning_CASIA-Iris-Thousand.csv` | Approach 1 ablation and tuning |
| `approach1_outputs/results/comparison_other_datasets.csv`, `missing_classifiers_CASIA-Iris-Thousand.csv` | Approach 1 k-fold on IITD, MMU and CASIA-Iris-Interval, and the missing Thousand classifier rows |
| `approach1_outputs/results/kfold_CASIA-Iris-Thousand_densenet121_771766.csv`, `test_CASIA-Iris-Thousand_densenet121_771766.csv` | Final Approach 1 k-fold and test results |
| `approach2_outputs/results/kfold_IITD_6eadd037c5.csv`, `test_IITD_6eadd037c5.csv`, `test_extra_IITD_6eadd037c5.csv` | Approach 2 k-fold and ablation results, the selected models' test results, and the Bayesian and pruned test results |
| `approach2_outputs/results/kfold_IITD_6eadd037c5_inception299.csv`, `kfold_IITD_6eadd037c5_eye.csv`, `kfold_IITD_6eadd037c5_crop.csv`, `kfold_IITD_d028ffad46.csv`, `kfold_CASIA-Iris-Thousand_e0b141399b.csv`, `pass_comparison.csv` | Approach 2 k-fold results for Inception-v3, the other input modes, full IITD and CASIA-Iris-Thousand |
| `approach3_outputs/results/grid_*.csv`, `kfold_summary_*.csv`, `kfold_overview_all_datasets.csv` | Approach 3 segmenter × feature results, every k-fold configuration, and the best of each study |
| `approach3_outputs/results/ablation_*.csv` | Approach 3 matcher, SIFT, encoder, segmentation and normalization ablations |
| `approach3_outputs/results/cnn_kfold_*.csv`, `cnn_by_segmenter_*.csv` | Approach 3 CNN results per fold and per segmenter |
| `approach3_outputs/results/test_all_datasets.csv`, `test_selected_all_datasets.csv`, `test_errors_all_datasets.csv`, `kfold_vs_test_all_datasets.csv` | Approach 3 test results on the four datasets, the selected configurations, errors by QC, and k-fold against test |
| `approach3_outputs/results/segmentation_summary_*.csv`, `segmentation_train_summary_*.csv`, `isocial_segmentation_summary.csv` | Segmentation quality checks |
| `approach3_outputs/results/paper_comparison_*.csv` | Comparison with papers 1, 9 and 15 |
