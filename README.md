# Speech Emotion Recognition Berbasis Audio Processing

The project classifies short speech segments and compares the predictions with listener labels on an excerpt from *Anatomy of a Fall*. See [plan.md](plan.md) for the seven-day checklist.

## Project folders

- **`data/raw/`** holds the source files used by the team.
  - **`data/raw/RAVDESS/`** contains 1,440 labeled speech WAV files in 24 actor folders. Odd-numbered actor folders are under `male/` and even-numbered actor folders are under `female/`. Keep each actor in a single training, validation, or test split.
  - **`data/raw/Argument_Audio/`** contains the trimmed scene MP4, which spans 1:26:50 to 1:37:01 in the source video. Use timestamps relative to the trimmed clip when marking segments. `00:00` in the clip is 1:26:50 in the source.
- **`data/annotations/`** is for shared dataset splits, scene timestamps, speaker turns, and listener labels. Use the same segment ID in annotations, feature tables, and predictions.
- **`data/processed/`** is for generated WAV segments and feature tables. Regenerate these files from the source audio and annotations when preprocessing changes.
- **`src/`** is for Python code that reads audio, extracts features, trains and evaluates the classifier, and predicts emotions on scene segments.
- **`outputs/`** is for trained models, evaluation plots, scene predictions, and demo exports.
- **`.venv/`** is the local environment that uv creates and manages.

Git ignores the local environment, source media, processed data, and generated outputs. Share source media separately when setting up another machine.

## Label
- 0 — neutral: Calm, matter-of-fact, low vocal tension.
- 1 — tense: Defensive, shouting, frustrated, strained pitch or clipped articulation.
- 2 — escalated: Crying, or acute emotional breakdown.
- -1 — discard: Overlapping crosstalk, footsteps/ambient noise, or clipped words too short to judge
## Python setup with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the project root. The project targets Python 3.12.

```powershell
uv sync --locked
uv run --locked python --version
```

Use `uv run extract.py` to regenerate the scene clips from `data/raw/Argument_Audio/full_scene.wav`. The input WAV must be mono at 16 kHz.

The emotion recognition encoder is [Microsoft WavLM Large](https://huggingface.co/microsoft/wavlm-large). Run `uv run python` and load it with Transformers. The first load downloads about 1.26 GB of weights to the Hugging Face cache.

```python
from transformers import WavLMModel

model = WavLMModel.from_pretrained("microsoft/wavlm-large").eval()
```

PyAV decodes audio from the scene MP4. NumPy and SciPy handle WAV input and signal processing, scikit-learn handles classification and evaluation, and Matplotlib generates plots for the report and demo.

## Day 2 workflow

Recover video-relative timestamps for the existing `raw_clips/` WAVs and regenerate the blank listener sheet. Both tables use the numeric clip ID, called `segment_id` in the manifest and `clip_id` in the listener sheet.

```powershell
uv run --locked python -m src.scene_segments data/raw/Argument_Audio/Anatomy-Of-A-Fall-01h26m50s-to-01h37m01s.mp4
uv run --locked template.py
```

Each listener should copy [labels_template.csv](labels_template.csv), listen independently, and fill in `label_id` using the scene label definitions above. For mixed or unclear delivery, write `mixed or unclear` in `label` and leave `label_id` blank. Add verified speaker names to [scene_segments.csv](data/annotations/scene_segments.csv) when available. `labels_dzikra.csv` contains the existing listener's labels.

Run both Day 2 comparisons from the project root. Each writes `features.csv`, `metrics.json`, and `models.pkl` under `outputs/day2/<dataset>/`.

```powershell
uv run --locked python -m src.day2_baseline ravdess
uv run --locked python -m src.day2_baseline scene
```

- **RAVDESS** uses its original neutral, sad, and angry labels, with 16 training actors, four validation actors, and four reserved test actors. [RAVDESS dataset](https://zenodo.org/records/1188976)
- **Scene** uses the existing neutral, tense, and escalated labels. Training uses blocks 0–23, validation uses blocks 24–29, and blocks 30–34 are reserved for testing. These clips come from one film and one listener's annotations.
- **Features** summarize 40 ms frames at 10 ms intervals. The pitch columns report median and standard deviation in Hz, plus the fraction of voiced frames. The energy columns report mean, standard deviation, and 95th percentile of frame RMS in dBFS. The classifier imputes missing pitch using training data.

## Preprocess the scene clips

```powershell
uv run --locked python -m src.preprocess_scene
```

The existing clips are mono at 16 kHz. Preprocessing removes each waveform's DC offset and applies a fixed −1 dB gain to every clip. It writes 16-bit PCM WAVs with the same filenames and sample counts to `data/processed/raw_clips/`, so the audio lines up with the existing segment timestamps. `manifest.csv` in that directory records the source and output paths, peak and RMS levels, source full-scale samples, and clips shorter than one second. The manifest includes every source clip.

### Preprocess the team’s argument cuts

```powershell
uv run --locked python -m src.preprocess_scene --input-dir data/raw/raw_clips --output-dir data/processed/argument_clips
```

The script averages the stereo channels, resamples to 16 kHz, removes DC offset, and applies a fixed −1 dB gain. It writes mono 16-bit PCM WAVs with the original track names. The manifest uses track numbers as segment IDs. These IDs come from the new cuts and need their own label mapping for training.

## WavLM Large on the preprocessed scene clips

```powershell
uv run --locked python -m src.wavlm_scene --clips-dir data/processed/raw_clips --output-dir outputs/day2/wavlm_scene_preprocessed
```

This command uses the pinned Microsoft checkpoint as a frozen encoder. It pools the last layer's frame means and standard deviations into a 2,048-value embedding per clip. A class-weighted logistic regression predicts `neutral`, `tense`, and `escalated` from the embeddings using labels from `labels_dzikra.csv`. It uses the same time-block split as the pitch-and-energy baseline and excludes `discard` rows from fitting and scoring.

The first run downloads about 1.26 GB into `outputs/huggingface/hub/`. Later runs reuse embeddings for audio files whose contents match the cache. Results include `classifier.pkl`, `embeddings.npz` with clip IDs, `metrics.json` with validation scores and a confusion matrix, and `validation_predictions.csv`. Keep the prediction file separate from the blind listener sheet. The test blocks are reserved for later evaluation.
