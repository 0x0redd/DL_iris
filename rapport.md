# Phase 1 — Dataset import and baseline data analysis

Source: `Phase 1.ipynb`. Every number below is read from the files in `phase1_outputs/`. The notebook writes those files when it runs.

## 1. What was done

- The notebook imports every corpus under `Dataset/` and opens every image: **28,615 images, 0 read failures, 0 filename/folder mismatches**.
- Five corpora were indexed into one catalog (`phase1_outputs/image_catalog.csv`): CASIA-Iris-Thousand, CASIA-Iris-Interval, IITD, MMU, I-SOCIAL-DB.
- `iris_thousands.csv` was checked against the files on disk. It is an index of CASIA-Iris-Thousand, not a sixth corpus.
- The identity unit is **one eye** (`subject-eye`, for example `437-R`). Left and right irises of the same person are different biometric instances and are not merged.

## 2. Inventory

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

## 3. Class balance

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

## 4. Photometry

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

## 5. I-SOCIAL-DB ground truth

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

## 6. Thousand index file

`iris_thousands.csv` has 20,000 rows with the columns `Label` and `ImagePath`. The paths point to a Kaggle directory. After rewriting the prefix to `Dataset/CASIA-Iris-Thousand/CASIA-Iris-Thousand/`:

- every path exists on disk;
- every `Label` matches the subject and eye in its path;
- the file set equals the files on disk, with none extra and none missing;
- there are 2,000 labels with 10 images each.

## 7. Baseline protocol that follows from the analysis

| Step | Dataset | Rule |
|---|---|---|
| 1 | CASIA-Iris-Thousand | Primary recognition set. Hold out the same number of images per eye, for example 2 test and 8 train, or a fixed probe. |
| 2 | IITD | Stratify by eye-class. Do not assume a left/right pair for a subject. |
| 3 | MMU | Sanity check only. It has 45 people, so a high accuracy here is not the result. |
| 4 | CASIA-Iris-Interval | Isolate the 23 single-image eyes before any hold-out split. Do not use a random image split, because eyes with 20 or more images would dominate accuracy. |
| Segmentation | I-SOCIAL-DB | The only set with ground truth. It is visible color, so measure the domain shift before using a segmenter trained there on the near-infrared sets. |

## 8. Limitations

- The saturated fraction is a specular proxy and not a glasses label.
- Sharpness is a comparison score across datasets.
- The I-SOCIAL-DB channel check covers a 40-image sample. Its color is plainly real.
- CASIA, IITD, and MMU have no masks or circles, so a segmenter can be judged only visually on them.

## 9. Files

| File | Content |
|---|---|
| `phase1_outputs/image_catalog.csv` | One row per image (28,615 rows) |
| `phase1_outputs/inventory.csv` | Per-dataset counts, size, mode |
| `phase1_outputs/class_balance.csv` | Images per eye-class |
| `phase1_outputs/eye_coverage.csv` | Subjects with left, right, or both eyes |
| `phase1_outputs/photometry_medians.csv` | Median photometry per dataset |
| `phase1_outputs/isocial_labels.csv` | Circles, masks, and geometry checks for I-SOCIAL-DB |
| `phase1_outputs/baseline_brief.txt` | Plain-text baseline summary |
