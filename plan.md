# Scene emotion recognition experiment plan

All four stages are complete for the 148-track scene dataset. Pitch/energy logistic regression with RAVDESS neighbors led the chronological holdout with **0.764 macro-F1** and recognized **13 of 16 escalated clips**. [Project overview](README.md) · [Experiment record](todo.md) · [Final report](outputs/argument_experiments/final.json)

## 1. Prepare and freeze the scene dataset

- [x] Prepare the 148-cut manifest and listener sheet with track IDs, processed paths, speakers, and MP4-relative timestamps. [Manifest](data/processed/argument_clips/manifest.csv) · [Listener sheet](labels.csv)
- [x] Label the new cuts `neutral`, `tense`, `escalated`, or `discard`. Exclude discarded cuts from fitting and scoring.
- [x] Sort by source timestamp and group clips using gaps of at least two seconds between annotated intervals. Reserve the last 29 clips for testing and use the earlier 119 for development. [Frozen split](data/annotations/argument_split.csv)
- [x] Record the track ID, processed path, exchange, label, and split in a shared table. Freeze the eligible clips and assignments before comparing models.
- [x] Verify that each of the three grouped development folds leaves all three classes in training. Development contains 76 neutral, 39 tense, and 4 escalated clips. The test passage contains 7 neutral, 6 tense, and 16 escalated clips.
- [x] Adapt the scene runners to read the shared exchange and split assignments and the nested `PSD-Track<number>.wav` paths.

## 2. Compare features and classifiers on development

Completed all five comparisons on the same grouped development folds. On audio-only features, eGeMAPS logistic regression led at 0.606 macro-F1, followed by eGeMAPS RBF-SVM at 0.500 and pitch/energy logistic regression at 0.486. [Development results](todo.md#development-results)

| Order | Run | Comparison |
| --- | --- | --- |
| 1 | Majority and six-feature pitch/energy + logistic regression | Measure the gain over the most frequent training label |
| 2 | eGeMAPS + logistic regression | Measure the gain from richer handcrafted features |
| 3 | Frozen WavLM Large + logistic regression | Compare learned features against both handcrafted feature sets |
| 4 | eGeMAPS + RBF-SVM | Compare classifiers with the feature set held fixed |

Use class-balanced classifiers, median imputation for missing acoustic measurements, and standardization fitted on the training data. Use L2 logistic regression with `C=1` and RBF-SVM with `C=1, gamma="scale"`. Retain the separate RAVDESS benchmark's original `neutral`, `sad`, and `angry` labels and 16/4/4 actor split.

## 3. Test RAVDESS neighbor features

Repeated all three logistic regression runs with neighbor features. For each representation, the runner standardized features on the 320 RAVDESS training clips, found the five closest clips by Euclidean distance, and appended their fractions labeled `neutral`, `sad`, and `angry`. Pooled development macro-F1 rose to 0.490 for pitch/energy, 0.611 for eGeMAPS, and 0.372 for WavLM. [Transfer results](todo.md#development-results)

## 4. Lock and evaluate the final systems

- [x] Lock majority, pitch/energy + logistic regression, and frozen WavLM Large + logistic regression as the headline systems. Both learned systems selected RAVDESS neighbor features by pooled development macro-F1. eGeMAPS and SVM were evaluated on development.
- [x] Refit the locked configurations on all development groups and evaluate once on the held-out groups.
- [x] Report test macro-F1, per-class recall, class counts, confusion matrices, and escalation errors. [Final scores](outputs/argument_experiments/final.json) · [Per-clip predictions](outputs/argument_experiments/final_predictions.csv)
