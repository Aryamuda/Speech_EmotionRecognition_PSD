# Speech Emotion Recognition Berbasis Audio Processing

This project compares speech emotion classifiers on a scene from *Anatomy of a Fall* and uses RAVDESS as a separate benchmark and a source of neighbor features. See [todo.md](todo.md) for the experiment sequence and [plan.md](plan.md) for the implementation checklist.

## Current scene dataset

The scene has 148 new cuts. The raw WAVs are in `data/raw/raw_clips/`, with matching 16 kHz mono WAVs in `data/processed/argument_clips/`. Both trees use the `Samuel`, `Sandra`, and `Both` folders and space-free names such as `PSD-Track125.wav`. The processed manifest maps each `segment_id` to its raw and processed paths. [Processed manifest](data/processed/argument_clips/manifest.csv)

The listener sheet already has a processed path, speaker, and MP4-relative start and end times for every track. The trimmed MP4 in `data/raw/Argument_Audio/` covers 1:26:50–1:37:01 in the film. Track numbers can differ from scene order. For tracks assembled from several cuts, the timestamps span the first through last matched audio. Track 6's timestamps exclude its long trailing padding, which is still present in the WAV. [Listener sheet](labels.csv)

**Next step:** Fill in the emotion labels, verify scene order and dialogue exchanges, then freeze the exchange-level development and test split before fitting the majority and six-feature pitch/energy baselines.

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
- The current scene runners still expect the legacy split via `block_id`. The preprocessing, timestamp, and template entry points also require adaptation for the current nested, renamed tracks and listener-sheet schema. Training and evaluation on the new cuts are pending. [Baseline runner](src/day2_baseline.py) · [WavLM runner](src/wavlm_scene.py) · [Preprocessing runner](src/preprocess_scene.py)
