# Combine both experiments in stages

**The very next step is to prepare the scene labels and freeze the split. The first model to run is pitch/energy + logistic regression.** Once that baseline works on the 148 new cuts, change one thing at a time. That gives you both comparisons without running every classifier on every feature set.

## 1. Prepare one scene dataset for every comparison

- Create a listener sheet from the processed manifest. Label each new track `neutral`, `tense`, `escalated`, or `discard`. The old clip IDs refer to different cuts. Processed manifest (D:/tugas/psd/data/processed/argument_clips/manifest.csv)
- Verify scene order, group neighboring cuts from the same dialogue exchange, and reserve the final whole exchanges closest to **20%** for testing. Use the earlier **~80%** for development. Record the track ID, processed path, exchange, label, and split in one shared table.
- Check class counts before training. The old training split had only **three escalated clips**, so coverage matters more at this stage than choosing between SVM and logistic regression. Use three exchange-grouped development folds if every training fold contains all three classes. If three folds are infeasible, try two. If two are also infeasible, use fixed model settings and report the coverage limitation. Previous scene results (D:/tugas/psd/outputs/baseline/scene/metrics.json)

## 2. Run the model comparisons in this order

Start each run with the clip’s own features. Use the same eligible clips and splits across runs. For the separate RAVDESS benchmark, retain the existing **16/4/4 actor split** and its original emotion labels.

|Order|Run|Question it answers|
|---|---|---|
|1|Majority and six-feature pitch/energy + logistic regression|How much do six acoustic measurements add over always predicting the most frequent training label?|
|2|eGeMAPS + logistic regression|Does a richer set of handcrafted voice measurements improve on those six?|
|3|Frozen WavLM Large + logistic regression|How do learned speech features compare with **both** handcrafted feature sets under the same classifier family?|
|4|eGeMAPS + RBF-SVM|Does changing the classifier improve predictions when the richer handcrafted features stay fixed?|

I’d put the **first SVM on eGeMAPS**. Run 2 gives it a direct control, and runs 1–3 already answer your team’s main question about representations. A pitch/energy SVM becomes worth adding if you later want to know whether the classifier choice matters even with only six measurements.

For the initial comparison, use class-balanced classifiers, median imputation for missing acoustic measurements, and training-only standardization. Use L2 logistic regression with `C=1` throughout and an RBF-SVM with `C=1, gamma="scale"` as the first nonlinear model. These fixed settings make the first run reproducible.

## 3. Test whether RAVDESS helps predict escalation

Repeat each of the three **logistic regression** scene runs with RAVDESS neighbor scores added. Within each feature set, standardize using the 320 RAVDESS training clips as the reference, find the five closest clips by Euclidean distance using audio alone, then append the fractions labeled _neutral_, _sad_, and _angry_. The scene classifier learns how those fractions relate to _neutral_, _tense_, and _escalated_.

Compare each run against **its own result from stage 2** on the same development folds. This answers your original transfer question directly. It also allows a meaningful finding if RAVDESS helps pitch/energy but adds little to WavLM, or vice versa.

## 4. Lock the three final systems and evaluate once

Keep the agreed headline comparison as **majority, pitch/energy + logistic regression, and frozen WavLM + logistic regression**. For each learned system, include neighbor scores only if they improve pooled development macro-F1. Keep the simpler version on a tie or when grouped validation is infeasible. Report eGeMAPS and SVM as supporting experiments so readers can see what richer features and a nonlinear classifier contributed.

Refit the chosen configurations on the full scene development set and evaluate once on the held-out exchanges. Report **macro-F1, per-class recall, class counts, and a confusion matrix**. In particular, show how many _escalated_ clips each system identified and how many it called _tense_. That count makes the result interpretable even with a small test set.
