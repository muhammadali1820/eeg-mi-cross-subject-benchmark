# Who can a motor-imagery BCI decode? Leakage, protocol and confound analysis of cross-subject decoding on EEGMMIDB

A leakage-free, statistically tested benchmark of classical and deep decoders for left vs right hand motor imagery on 103 subjects of the PhysioNet EEG Motor Movement/Imagery Dataset, with control analyses that test **what signal the decoders actually use**.

**Author:** Muhammad Ali · [GitHub](https://github.com/muhammadali1820) · [LinkedIn](https://linkedin.com/in/muhammad-ali-software)

## Key findings

| | Result (strict subject-independent evaluation, 103 unseen subjects) |
|---|---|
| Classical baselines | CSP+LDA **62.4%** (95% CI 59.9–65.0), Riemannian tangent space **61.7%** (59.7–63.7); not significantly different (p_Holm = 1.0) |
| Deep model, all 64 channels | EEGNet **75.1%** (72.9–77.2), significantly above both classical models (+12.6 and +13.4 points, p_Holm < 0.0001) |
| **Confound control** | Restricted to 21 sensorimotor channels, EEGNet falls to **64.4%** and is **no longer significantly better than CSP+LDA on the same channels** (+2.5 points, p_Holm = 0.06). Eight prefrontal/periocular channels alone give **65.0%**, statistically indistinguishable from the sensorimotor set. CSP+LDA is unaffected by the restriction (62.4% → 61.9%, p_Holm = 1.0). |
| Leakage (subject overlap) | Small and model-dependent: Riemannian +4.1 points (p_Holm = 0.0003), EEGNet +0.6 (p = 0.43, n.s.), CSP+LDA −2.3 points on average over three split seeds |
| Neurophysiology | Subject-averaged spectra and topographies show the expected contralateral mu/beta desynchronisation over C3/C4 |

**Interpretation.** Most of EEGNet's advantage over CSP on this dataset is consistent with the network exploiting non-sensorimotor, most likely ocular, activity (subjects can look toward the left/right target) rather than better decoding of motor imagery. A defensible estimate of cross-subject *motor-imagery* decoding here is about 62–64%. These conclusions come from channel-subset controls without EOG channels, so they are strong evidence, not proof.

---

## 1. Research questions and hypotheses

Published accuracies on this dataset vary widely, partly because evaluation protocols differ. This project asks:

- **RQ1. Leakage.** How much does a trial-level split (subjects shared between train and test) inflate accuracy compared with a strict subject-level split?
  *H1: every model scores higher under the leaky split.*
- **RQ2. Models.** Under strict subject-independent evaluation, how do CSP+LDA, Riemannian tangent-space classification and EEGNet compare?
  *H2: EEGNet beats CSP+LDA but not the Riemannian model.*
- **RQ3. Confounds (added after RQ2).** Does EEGNet's advantage come from sensorimotor activity or from non-motor channels?

| Hypothesis | Outcome |
|---|---|
| H1 | **Not supported.** Inflation is small and depends on the model (−3.9 to +4.1 points; EEGNet +0.6, n.s.). |
| H2 | **Partly supported.** EEGNet beats both classical models, and the classical models are equal, but the advantage largely disappears on sensorimotor channels (RQ3). |

## 2. Data

| Item | Value |
|---|---|
| Dataset | PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0 (BCI2000), 64 channels, 160 Hz, EDF+ |
| Task | Imagined opening/closing of the left vs right fist, runs 4, 8, 12 (`T1` = left, `T2` = right, mapping read from MNE annotations) |
| Subjects | 103 of 109 |
| Trials | 4,616 (2,328 left / 2,288 right), 42–45 per subject |
| Preprocessing | `eegbci.standardize`, `colin27_1005` montage, 8–30 Hz FIR band-pass on each subject's continuous recording, epochs 0–4 s after cue onset → `64 × 641` samples; no baseline correction, no artifact removal |

**Excluded subjects (audited, not assumed).** Subjects 38, 88, 89, 92, 100 and 104 are commonly excluded. Our own check found problems in only three of them:

| Subject | Sampling rate | Trials | Our check |
|---|---|---|---|
| 88, 92 | 128 Hz | 57 | Fails |
| 100 | 128 Hz | 36 | Fails |
| 38, 89 | 160 Hz | 45 | Passes |
| 104 | 160 Hz | 42 | Passes |

38, 89 and 104 are excluded only to stay comparable with prior work (`results/tables/excluded_subjects_check.csv`).

## 3. Evaluation protocol

- **Strict (main):** 5-fold `GroupKFold` with groups = subject (82–83 training and 20–21 test subjects per fold). Test subjects are never used for fitting, normalisation, early stopping or model selection. Subject overlap is checked with `assert` in every fold. The same folds are used for every model (`fold_assignment.csv`).
- **Leaky (deliberately wrong, RQ1 only):** 5-fold `StratifiedKFold` over pooled trials. All 103 test subjects also appear in training in every fold.
- **Within-subject (reference):** a separate model per subject, 5-fold stratified CV on that subject's ~45 trials.
- **EEGNet training:** Adam (lr 1e-3), batch 64, up to 100 epochs, early stopping (patience 15) on balanced accuracy of **held-out validation subjects** (10% of the training subjects). Three seeds (0, 1, 2) for the strict protocol, one seed for the leaky and control runs. Each trial is divided by its own global standard deviation. This uses no cross-trial statistics and, unlike per-channel z-scoring, keeps the C3/C4 power contrast. Hyperparameters were fixed in advance, not tuned.
- **Metrics:** balanced accuracy (primary), macro F1, Cohen's κ, per-subject balanced accuracy. Per-subject chance threshold from a one-sided binomial test (64.4% for 45 trials, p < 0.05).
- **Statistics:** paired Wilcoxon signed-rank tests on per-subject accuracy with Holm correction, and percentile bootstrap 95% CIs over subjects (10,000 resamples).

## 4. Results

### 4.1 Neurophysiological sanity check

![PSD difference](results/figures/fig3_psd_right_minus_left.png)
![Topomap](results/figures/fig4_topomap_right_minus_left.png)

Right-hand imagery lowers mu/beta power over C3 relative to left-hand imagery, and the reverse holds over C4. The difference is largest near 11–12 Hz (about −0.4 dB at C3 and +0.7 dB at C4) with a second effect in the beta band. The topography shows the expected left-central/right-central pattern, plus effects at the frontal edge that already hint at ocular activity.

### 4.2 Strict subject-independent comparison

| Model | Channels | Mean per-subject bal. acc. | 95% CI | Subjects above chance threshold | Subjects ≤ 50% |
|---|---|---|---|---|---|
| Chance (majority class) | – | 50.0% | – | 0% | – |
| CSP+LDA | 64 | 62.4% | 59.9–65.0 | 37.9% | 25 |
| Riemannian TS + LR | 64 | 61.7% | 59.7–63.7 | 35.9% | 18 |
| CSP+LDA | 21 motor | 61.9% | 59.6–64.3 | 35.0% | 24 |
| **EEGNet (3 seeds)** | 64 | **75.1%** | 72.9–77.2 | **82.5%** | 1 |
| EEGNet (seed 0) | 21 motor | 64.4% | 62.1–66.7 | 42.7% | 9 |
| EEGNet (seed 0) | 8 prefrontal/periocular | 65.0% | 62.7–67.2 | 45.6% | 8 |
| EEGNet (seed 0) | 9 parieto-occipital | 58.8% | 57.0–60.6 | 24.3% | 20 |

Fold-level results: CSP+LDA 62.24 ± 2.25%, Riemannian 61.55 ± 3.15%, EEGNet 74.92 ± 3.69% over 15 runs (seed means 74.44, 76.51, 73.82%). Macro F1 and κ: CSP+LDA 0.622 / 0.245, Riemannian 0.616 / 0.231.

![Per-subject comparison](results/figures/fig10_final_per_subject_comparison.png)

### 4.3 Channel-subset control (RQ3)

![Channel controls](results/figures/fig9_channel_controls_all.png)

| EEGNet input (seed 0, strict folds) | Fold mean ± std |
|---|---|
| All 64 channels | 74.44 ± 3.03% |
| Sensorimotor (FC/C/CP, 21) | 64.36 ± 3.60% |
| Ocular + frontal + visual (Fp/AF/F + PO/O/Iz, 26) | 69.13 ± 4.90% |
| Prefrontal/periocular only (Fp/AF, 8) | 64.97 ± 3.51% |
| Parieto-occipital only (PO/O/Iz, 9) | 58.73 ± 1.63% |

The CSP spatial patterns tell a consistent story. Two of the six components are centred over right and left sensorimotor cortex, two lie at the frontal edge (likely ocular), but removing non-motor channels does not change CSP+LDA accuracy.

![CSP patterns](results/figures/fig11_csp_patterns.png)

### 4.4 Statistical tests (paired Wilcoxon, Holm-corrected over 8 comparisons)

| A vs B | Mean diff. (pts) | A better in | p_Holm |
|---|---|---|---|
| EEGNet (64) vs CSP+LDA (64) | +12.6 | 89.3% of subjects | < 0.0001 |
| EEGNet (64) vs Riemannian (64) | +13.4 | 86.4% | < 0.0001 |
| CSP+LDA (64) vs Riemannian (64) | +0.7 | 49.5% | 1.0 |
| EEGNet (64) vs EEGNet (motor 21) | +10.6 | 83.5% | < 0.0001 |
| EEGNet (motor 21) vs CSP+LDA (motor 21) | +2.5 | 57.3% | 0.061 |
| CSP+LDA (64) vs CSP+LDA (motor 21) | +0.5 | 49.5% | 1.0 |
| EEGNet (prefrontal 8) vs EEGNet (motor 21) | +0.5 | 48.5% | 1.0 |
| EEGNet (motor 21) vs EEGNet (parieto-occipital 9) | +5.6 | 69.9% | < 0.0001 |

### 4.5 Leakage and protocol (RQ1)

![Protocols](results/figures/fig6_leakage_protocols.png)

| Model | Strict | Leaky (wrong) | Within-subject | Leaky − strict | p_Holm |
|---|---|---|---|---|---|
| CSP+LDA | 62.24 ± 2.25% | 58.29 ± 3.15% | 62.62% | −3.95 | < 0.0001 (lower) |
| Riemannian TS + LR | 61.55 ± 3.15% | 65.69 ± 1.04% | 63.87% | +4.14 | 0.0003 |
| EEGNet (seed 0) | 74.56% | 75.19% | – | +0.62 | 0.43 (n.s.) |

The CSP+LDA drop under the leaky split repeats across split seeds (58.29, 60.51, 60.89%; mean 59.90 ± 1.15%), so it is not chance, but we have not identified its cause. Per-subject models trained on ~36 trials perform about as well as models trained on ~80 other subjects.

### 4.6 Efficiency

| Model | Parameters | CPU time per 4 s window |
|---|---|---|
| CSP+LDA | – | 1.4 ms |
| EEGNet | 2,770 | 6.7 ms |

Both are well within real-time limits.

## 5. Discussion

1. **Report what the model uses, not only how well it scores.** A 12.6-point deep-learning gain over CSP would normally be presented as a headline result. The channel controls show that most of this gain is matched by eight periocular channels, and that on sensorimotor channels alone EEGNet and CSP+LDA are statistically indistinguishable. Leakage studies such as Brookshire et al. (2024) focus on subject overlap. On this dataset, a task confound has a larger effect than subject overlap.
2. **Subject overlap is not the main source of optimism here.** With pooled training over ~80 subjects, sharing subjects between train and test changed accuracy by only a few points. Larger inflations reported elsewhere may come from other forms of leakage, such as within-subject segment splits or test-set model selection, which were not tested here.
3. **BCI inefficiency is substantial.** Even for the best model, accuracy varies widely across subjects, and for the classical models fewer than 40% of subjects exceed the per-subject significance threshold.

## 6. Limitations

- Single dataset, offline analysis, 160 Hz sampling, ~45 trials per subject.
- No EOG channels, so the ocular interpretation rests on channel-subset controls rather than direct eye-movement measurements. Volume conduction means channel groups are not perfectly separable.
- Control and leakage runs for EEGNet use a single seed. EEGNet hyperparameters and CSP components were fixed, not tuned (no nested CV). One EEGNet run reached the 100-epoch cap.
- No artifact rejection (ICA/regression) was applied, deliberately, to expose the confound.
- Three commonly excluded subjects (38, 89, 104) passed our checks and are excluded only for comparability.

## 7. Future work

- Artifact correction (ICA with frontal channels as EOG proxies) and re-evaluation of all models.
- Riemannian re-centering / alignment across subjects, and calibration with 5–20 trials from the new user.
- Resting-state predictors of per-subject performance (Blankertz et al., 2010) using runs 1–2.
- Short-window (1–2 s) decoding for online use, and replication on datasets with EOG channels.

## 8. Reproducing the results

1. Open `notebooks/01_eeg_mi_benchmark.ipynb` in Google Colab with a **T4 GPU** runtime.
2. Run the cells in order. Raw data are downloaded automatically from PhysioNet by MNE and cached on Google Drive (~750 MB).
3. Approximate runtime on Colab T4: data build ~9 min, classical models ~10 min, leakage study ~20 min, EEGNet (20 runs) ~40 min, controls and statistics ~25 min.

All numbers in this README were produced by the notebook and are stored in `results/tables/`. `src/` contains the same logic refactored into importable modules. Seeds are fixed (42 for splits, 0–2 for EEGNet), and exact package versions are in `requirements.txt`.

```
├── notebooks/01_eeg_mi_benchmark.ipynb   # full pipeline (reference implementation)
├── src/
│   ├── data.py      # download, filtering, epoching, subject audit, caching
│   ├── models.py    # CSP+LDA, Riemannian, EEGNet, channel groups
│   ├── eval.py      # splits, protocols, EEGNet training, statistics
│   └── plots.py     # figures
├── results/
│   ├── tables/      # every reported number (CSV)
│   └── figures/     # every figure (PNG)
├── models/          # EEGNet weights (.pt) and test-set predictions (.npz)
├── requirements.txt
└── LICENSE
```

## References

1. Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset* (version 1.0.0). PhysioNet. https://doi.org/10.13026/C28G6P
2. Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: A general-purpose brain-computer interface (BCI) system. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034–1043.
3. Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013. https://doi.org/10.1088/1741-2552/aace8c
4. Schirrmeister, R. T., et al. (2017). Deep learning with convolutional neural networks for EEG decoding and visualization. *Human Brain Mapping*, 38(11), 5391–5420. https://doi.org/10.1002/hbm.23730
5. Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012). Multiclass brain–computer interface classification by Riemannian geometry. *IEEE Transactions on Biomedical Engineering*, 59(4), 920–928. https://doi.org/10.1109/TBME.2011.2172210
6. Jayaram, V., & Barachant, A. (2018). MOABB: trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering*, 15(6), 066011. https://doi.org/10.1088/1741-2552/aadea0
7. Blankertz, B., Sannelli, C., Halder, S., Hammer, E. M., Kübler, A., Müller, K.-R., Curio, G., & Dickhaus, T. (2010). Neurophysiological predictor of SMR-based BCI performance. *NeuroImage*, 51(4), 1303–1309. https://doi.org/10.1016/j.neuroimage.2010.03.022
8. Brookshire, G., et al. (2024). Data leakage in deep learning studies of translational EEG. *Frontiers in Neuroscience*, 18, 1373515. https://doi.org/10.3389/fnins.2024.1373515
9. Dose, H., Møller, J. S., Iversen, H. K., & Puthusserypady, S. (2018). An end-to-end deep learning approach to MI-EEG signal classification for BCIs. *Expert Systems with Applications*, 114. https://doi.org/10.1016/j.eswa.2018.08.031
10. Wang, X., et al. (2020). An accurate EEGNet-based motor-imagery brain–computer interface for low-power edge computing. arXiv:2004.00077.

Software: MNE-Python, pyRiemann, braindecode, PyTorch, scikit-learn, SciPy, statsmodels.

## License

Code: MIT. The dataset is distributed by PhysioNet under the Open Data Commons Attribution License v1.0. Cite reference 1 and 2 when using it.
