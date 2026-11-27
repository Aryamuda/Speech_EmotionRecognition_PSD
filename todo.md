# Argument-cut experiments

The frozen split in `data/annotations/argument_split.csv` uses a two-second gap between annotated intervals to mark dialogue groups. The final 29 cuts start at 464.143 seconds. The 119 development cuts use three grouped folds. Track 6 uses the corrected 2.906-second source and is processed as mono PCM16 at 16 kHz.

From the project root, use a Python 3.12 environment with the project dependencies plus openSMILE, PyTorch, and Transformers. The run used openSMILE 2.6.0, PyTorch 2.15.0 (CPU), Transformers 5.24.1, and scikit-learn 1.9.1. The WavLM runner uses the pinned revision in `src/wavlm_scene.py`, cached under `outputs/huggingface/hub`. The corrected Track 6 source goes alongside the raw media.

```powershell
python -m src.argument_experiments --models majority pitch_energy_logistic
python -m src.argument_experiments --transfer --models egemaps_logistic egemaps_rbf_svm
python -m src.argument_experiments --transfer --models pitch_energy_logistic wavlm_logistic
python -m src.argument_experiments --transfer --final --models majority pitch_energy_logistic wavlm_logistic
```

Development commands write pooled out-of-fold scores and per-track predictions to `outputs/argument_experiments`. Transfer runs compare audio-only features with five-neighbor RAVDESS emotion fractions. Final evaluation uses the higher development macro-F1 for each headline model and favors audio-only on ties. It writes `final.json`, `final_predictions.csv`, and `models.pkl`.

The old-cut comparison is recorded in `outputs/experiments/comparison.json`. The separate RAVDESS benchmark retains its 16/4/4 actor split.

## Development results

The three grouped folds cover 76 neutral, 39 tense, and 4 escalated cuts. Scores are pooled out-of-fold macro-F1.

| Model | Audio only | With RAVDESS neighbors | Gain |
| --- | ---: | ---: | ---: |
| Majority | 0.260 | — | — |
| Pitch/energy + logistic regression | 0.486 | 0.490 | +0.004 |
| eGeMAPS + logistic regression | 0.606 | **0.611** | +0.005 |
| Frozen WavLM Large + logistic regression | 0.368 | 0.372 | +0.004 |
| eGeMAPS + RBF-SVM | 0.500 | — | — |

[Baseline report](outputs/argument_experiments/development_majority_pitch_energy_logistic.json) · [eGeMAPS and SVM report](outputs/argument_experiments/development_transfer_egemaps_logistic_egemaps_rbf_svm.json) · [Pitch/energy and WavLM transfer report](outputs/argument_experiments/development_transfer_pitch_energy_logistic_wavlm_logistic.json)

## Chronological holdout results

The 29 test cuts contain 7 neutral, 6 tense, and 16 escalated examples. Both learned headline models used the RAVDESS neighbor variant selected on development macro-F1.

| Model | Macro-F1 | Accuracy | Neutral recall | Tense recall | Escalated recall | Escalated called tense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | 0.130 | 24.1% | 7/7 | 0/6 | 0/16 | 0 |
| Pitch/energy + logistic regression + neighbors | **0.764** | **79.3%** | 5/7 | 5/6 | **13/16** | 3 |
| Frozen WavLM Large + logistic regression + neighbors | 0.381 | 37.9% | 7/7 | 4/6 | 0/16 | 15 |

These scores describe performance on later dialogue from this scene. The saved report includes full confusion matrices. [Final report](outputs/argument_experiments/final.json) · [Per-clip predictions](outputs/argument_experiments/final_predictions.csv) · [Fitted models](outputs/argument_experiments/models.pkl)
