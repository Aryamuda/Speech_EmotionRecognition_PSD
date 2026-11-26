# Scene emotion recognition experiment plan

Work through the four stages in order. The current scene inventory has 148 tracks with paths, timestamps, and speakers. Emotion labels and exchange assignments are pending. [Project overview](README.md) · [Roadmap](todo.md)

## 1. Prepare and freeze the scene dataset

- [x] Prepare the 148-cut manifest and listener sheet with track IDs, processed paths, speakers, and MP4-relative timestamps. [Manifest](data/processed/argument_clips/manifest.csv) · [Listener sheet](labels.csv)
- [ ] Label the new cuts `neutral`, `tense`, `escalated`, or `discard`. Exclude discarded cuts from fitting and scoring.
- [ ] Verify scene order by timestamp and group neighboring cuts from the same dialogue exchange. Reserve the final whole exchanges nearest 20% of eligible clips for testing and use the earlier approximately 80% for development.
- [ ] Record the track ID, processed path, exchange, label, and split in a shared table. Freeze the eligible clips and assignments before comparing models.
- [ ] Check class counts in development and test. Use three exchange-grouped development folds if every training fold contains all three scene classes. Otherwise try two folds. If two are infeasible, use fixed settings and report the coverage limitation. The legacy training set had three escalated clips. [Legacy metrics](outputs/baseline/scene/metrics.json)
- [ ] Adapt the scene runners to read the shared exchange and split assignments and the nested `PSD-Track<number>.wav` paths.

## 2. Compare features and classifiers on development

Use the same eligible cuts and exchange folds for every scene run. Start with each clip's own features and run the comparisons in this order.

| Order | Run | Comparison |
| --- | --- | --- |
| 1 | Majority and six-feature pitch/energy + logistic regression | Measure the gain over the most frequent training label |
| 2 | eGeMAPS + logistic regression | Measure the gain from richer handcrafted features |
| 3 | Frozen WavLM Large + logistic regression | Compare learned features against both handcrafted feature sets |
| 4 | eGeMAPS + RBF-SVM | Compare classifiers with the feature set held fixed |

Use class-balanced classifiers, median imputation for missing acoustic measurements, and standardization fitted on the training data. Use L2 logistic regression with `C=1` and RBF-SVM with `C=1, gamma="scale"`. Retain the separate RAVDESS benchmark's original `neutral`, `sad`, and `angry` labels and 16/4/4 actor split.

## 3. Test RAVDESS neighbor features

Repeat the three logistic regression scene runs with neighbor features. Within each representation, standardize features using the 320 RAVDESS training clips as the reference. Find the five closest RAVDESS training clips by Euclidean distance on audio features, then append their fractions labeled `neutral`, `sad`, and `angry`. Compare each augmented run to its audio-only version on the same development folds using pooled macro-F1.

## 4. Lock and evaluate the final systems

- [ ] Lock majority, pitch/energy + logistic regression, and frozen WavLM Large + logistic regression as the headline systems. Include RAVDESS neighbor features for a learned system only if they improve pooled development macro-F1. Use the audio-only version for ties or when grouped validation is infeasible. Report eGeMAPS and SVM as supporting experiments.
- [ ] Refit the locked configurations on all development exchanges and evaluate once on the held-out exchanges.
- [ ] Report test macro-F1, per-class recall, class counts, and a confusion matrix. Show how many escalated clips each system identified and how many it predicted as tense.
