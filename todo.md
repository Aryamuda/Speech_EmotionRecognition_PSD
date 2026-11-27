# Model comparison using the current workspace

The comparison uses `labels_dzikra.csv` and its existing split: blocks 0–23 train, 24–29 validation, 30–34 reserved test. Blank and -1 label rows are excluded. The separate 148-track `labels.csv` is not part of this legacy comparison.

## Implemented comparison

Run from the repository root:

```powershell
uv run --locked python -m src.experiments --manifest labels_dzikra.csv --output-dir outputs/experiments
```

The runner compares:

1. Majority classifier.
2. Six pitch/energy features + class-balanced Logistic Regression.
3. eGeMAPSv02 Functionals + class-balanced Logistic Regression.
4. Frozen WavLM Large embeddings + class-balanced Logistic Regression.
5. eGeMAPSv02 Functionals + class-balanced RBF-SVM (`C=1`, `gamma="scale"`).

The saved pitch/energy table and WavLM scene embeddings are reused when clip IDs match. eGeMAPS is extracted with the locked openSMILE dependency and cached in the output directory. Preprocessing and standardization are fitted on training rows. Models are compared on validation blocks 24–29, refit on blocks 0–29, and evaluated once on reserved blocks 30–34. Do not tune using test results.

## Separate RAVDESS benchmark

Keep the existing RAVDESS benchmark separate from the scene comparison. It uses the original `neutral`, `sad`, and `angry` labels and the existing 16/4/4 actor split (320 train, 80 validation, 80 test clips). Its current saved pitch/energy results are in `outputs/baseline/ravdess/`. Do not add RAVDESS neighbor-transfer features to the scene runner.

## Reporting

Results go to `outputs/experiments/comparison.json`; fitted models go to `outputs/experiments/models.pkl`. Report class counts, validation and test macro-F1, per-class recall, confusion matrices, and escalated clips identified versus classified as tense. Training contains only three escalated examples, so interpret those scores cautiously.
