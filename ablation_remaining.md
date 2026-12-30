# What is left for a full ablation study

The ablation runs defined in the Approach 1, Approach 2 and Approach 3 notebooks are complete. What remains is the set of factors, models, and datasets those runs did not cover.

- [x] marks work that is already done.
- [ ] marks work that is still left.

## Already done

- [x] **Approach 1:** tap layers, pooling, input size, PCA size and whitening, on all six backbones, scored with `nn_matcher` and LDA. The same configurations were also scored with the MLP. Classifier tuning covered `nn_matcher`, `knn`, ridge, LDA, `svm_linear` and the MLP. Extra factors covered `tap_norm`, standardization, L2 normalization and PCA turned off, on DenseNet-121 and ResNet-50. Preprocessing covered CLAHE, the noise masks, strip size, radial range and dropping QC failures. The backbone comparison was also run on IITD, MMU and CASIA-Iris-Interval.
- [x] **Approach 1, missing classifier runs:** DenseNet-121 `svm_rbf` reached k-fold rank-1 0.679. Random forest on every backbone, sklearn `SVM` on DenseNet-121 and Inception-v3, and Inception-v3 `svm_rbf` were skipped for lack of resources. Finished scores already obtained are kept.
- [x] **Approach 3:** rotation shift, class aggregation, Daugman normalization, amplitude mask and log-Gabor template size, on CASIA-Iris-Thousand and MMU. The segmenter × feature grid is also complete on both datasets.
- [x] **Approach 2:** its initial experiments compare output activations, IrisNet hidden activations, two Bayesian methods and pruning, all on 100 IITD eyes.
- [x] **Approach 2, Bayesian and pruned test evaluation:** section 8.3 scored Bayes-by-Backprop, MC dropout, and magnitude pruning at 50%, 80% and 90%, and 30% filter pruning, on the same 100 IITD test probes. Results are in `test_extra_IITD_6eadd037c5.csv`. Test rank-1 is 0.99, 0.98, 0.98, 0.95, 0.43 and 0.02. The main test table now covers softmax, ArcFace, ArcFace with m = 0.20 and ArcFace with s = 64.
- [x] **Approach 2, architectures:** VGG-19, Inception-v3 at 299×299, `custom_cnn`, `condensed2ch` and `cnn_vit` were trained on all 4 folds. Notebook: section 6.6.
- [x] **Approach 2, input modes:** `eye` and `crop` were trained with softmax and ArcFace and compared with `strip` on the same 100 IITD eyes. Notebook: section 6.10.
- [x] **Approach 2, full datasets:** softmax and ArcFace were trained with k-fold on all 435 IITD eyes and on all 2,000 CASIA-Iris-Thousand eyes. Notebook: section 6.10. These two full-dataset runs have k-fold results; their held-out test sets were not evaluated.
- [x] **Approach 2, head hyperparameters:** ArcFace scale and margin, label smoothing, and the entmax parameter were varied. Notebook: section 6.7.
- [x] **Approach 2, Bayesian settings:** prior width, KL weight, dropout rate and number of MC samples were varied. Notebook: section 6.8.
- [x] **Approach 2, training settings:** augmentation, learning rate, optimizer, and training the output layer only with a frozen backbone were varied. Notebook: section 6.9.

## Approach 3, still left

- [ ] Ablate the SIFT voting settings: `sift_k`, `sift_ratio`, `sift_tol_px`, and the SIFT keypoint settings.
- [ ] Vary the matcher settings `shift_step_deg` and `min_valid_frac`.
- [ ] Vary the encoder settings: log-Gabor wavelength and bandwidth, 2-D Gabor wavelengths and sampling, and the DCT bands and coefficients.
- [ ] Add the missing pairwise fusions, log-Gabor + DCT and 2-D Gabor + DCT.
- [ ] Repeat the matcher ablation for the other segmenters and for SIFT. It was run only on the best Hamming configuration of each dataset.
- [ ] Vary segmentation settings and normalization settings, including CLAHE and the noise masks.
- [ ] Run the CNN path with each segmenter. It was run only with GMM on Thousand and with IDO on MMU.
- [ ] Run recognition on IITD and CASIA-Iris-Interval.

## Search design

- [ ] The ablations are greedy: each chosen value is kept for the next factor. A full combination of the factors has not been run.
