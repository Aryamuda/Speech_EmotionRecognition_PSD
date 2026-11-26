# Speech Emotion Recognition Berbasis Audio Processing

This project compares speech emotion classifiers on a scene from *Anatomy of a Fall* and uses RAVDESS as a separate benchmark and a source of neighbor features. See [todo.md](todo.md) for the experiment sequence and [plan.md](plan.md) for the implementation checklist.

## Current scene dataset

The scene has 148 new cuts. The raw WAVs are in `data/raw/raw_clips/`, with matching 16 kHz mono WAVs in `data/processed/argument_clips/`. Both trees use the `Samuel`, `Sandra`, and `Both` folders and space-free names such as `PSD-Track125.wav`. The processed manifest maps each `segment_id` to its raw and processed paths. [Processed manifest](data/processed/argument_clips/manifest.csv)

The listener sheet already has a processed path, speaker, and MP4-relative start and end times for every track. The trimmed MP4 in `data/raw/Argument_Audio/` covers 1:26:50–1:37:01 in the film. Track numbers can differ from scene order. For tracks assembled from several cuts, the timestamps span the first through last matched audio. Track 6's timestamps exclude its long trailing padding, which is still present in the WAV. [Listener sheet](labels.csv)

The legacy `labels_dzikra.csv` maps `label_id` 0/1/2 to neutral/tense/escalated and `block_id` groups to train/validation/test. Its `raw_clips/clip_####.wav` audio is used by the legacy experiments. The separate 148 `PSD-Track*.wav` cuts use `labels.csv` and are not part of this comparison.

| `label_id` | `label` | Listening criteria |
| --- | --- | --- |
| 0 | `neutral` | Calm, matter-of-fact delivery with low vocal tension |
| 1 | `tense` | Defensive, frustrated, strained, clipped, or shouting delivery |
| 2 | `escalated` | Crying or acute emotional breakdown |
| -1 | `discard` | Crosstalk, noise, or fragments that make emotion unreliable to judge |

## Setup

The project targets Python 3.12. Install uv and run from the project root.

```powershell
uv sync --locked
uv run --locked python --version
```

Source media and local model caches are shared separately. The PyAV, SciPy, scikit-learn, and Transformers workflows live in `src/`.

## Existing runners and results

- The pitch/energy runner computes six features from 40 ms frames at 10 ms intervals. Pitch features are median F0, F0 standard deviation, and voiced-frame fraction. Energy features are mean, standard deviation, and 95th percentile of frame RMS in dBFS. The separate RAVDESS benchmark uses `neutral`, `sad`, and `angry`, with 16/4/4 actors and 320/80/80 eligible clips across train, validation, and test. [RAVDESS baseline metrics](outputs/baseline/ravdess/metrics.json)
- The existing scene pitch/energy and frozen WavLM Large results use the legacy cuts and `labels_dzikra.csv`. WavLM pools the final-layer mean and standard deviation into a 2,048-value embedding. The legacy scene training set had three escalated clips. [Pitch/energy metrics](outputs/baseline/scene/metrics.json) · [WavLM metrics](outputs/baseline/wavlm_scene/metrics.json)
- The existing `day2_baseline` and `wavlm_scene` commands target the legacy scene split via `block_id`. Use the `experiments` runner below for comparisons on the labeled legacy scene data. [Baseline runner](src/day2_baseline.py) · [WavLM runner](src/wavlm_scene.py) · [Preprocessing runner](src/preprocess_scene.py)

## Experiment comparison runner

`src.experiments` accepts the existing `labels_dzikra.csv` schema: `clip_id`, `filepath`, `label_id`, and `block_id`. It preserves the established block split: blocks 0–23 train, 24–29 validation, and 30–34 reserved test. Rows with blank or -1 `label_id` are omitted.

Run from the repository root:

```powershell
uv run --locked python -m src.experiments --manifest labels_dzikra.csv --output-dir outputs/experiments
```

The runner reuses the saved pitch/energy feature table and WavLM embeddings when their clip IDs match, and extracts eGeMAPSv02 Functionals with openSMILE. It compares majority, pitch/energy + Logistic Regression, eGeMAPS + Logistic Regression, WavLM + Logistic Regression, and eGeMAPS + RBF-SVM. RAVDESS is not part of this comparison.

The runner compares on validation blocks 24–29, refits each model on blocks 0–29, and reports reserved blocks 30–34 once. `outputs/experiments/comparison.json` contains split counts, validation/test macro-F1, per-class recall, confusion matrices, and escalation error counts; `models.pkl` contains fitted models. Treat the legacy block split as fixed for comparability with existing results.
