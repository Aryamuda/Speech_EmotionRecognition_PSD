# Speech Emotion Recognition Berbasis Audio Processing

The project classifies short speech segments and compares the predictions with listener labels on an excerpt from *Anatomy of a Fall*. See [plan.md](plan.md) for the seven-day checklist.

## Project folders

- **`data/raw/`** holds the source files used by the team.
  - **`data/raw/RAVDESS/`** contains 1,440 labeled speech WAV files in `Actor_01` through `Actor_24`. Read these 24 folders and keep each actor in a single training, validation, or test split. The nested `audio_speech_actors_01-24/` folder is a duplicate, so exclude it from dataset scans.
  - **`data/raw/Argument_Audio/`** contains the trimmed scene MP4, which spans 1:26:50 to 1:37:01 in the source video. Use timestamps relative to the trimmed clip when marking segments. `00:00` in the clip is 1:26:50 in the source.
- **`data/annotations/`** is for shared dataset splits, scene timestamps, speaker turns, and listener labels. Use the same segment ID in annotations, feature tables, and predictions.
- **`data/processed/`** is for generated WAV segments and feature tables. Regenerate these files from the source audio and annotations when preprocessing changes.
- **`src/`** is for Python code that reads audio, extracts features, trains and evaluates the classifier, and predicts emotions on scene segments.
- **`outputs/`** is for trained models, evaluation plots, scene predictions, and demo exports.
- **`.venv/`** holds the Python interpreter and installed packages for this machine.

Git ignores the local environment, source media, processed data, and generated outputs. Share source media separately when setting up another machine.

## Label
- 0 — neutral: Calm, matter-of-fact, low vocal tension.
- 1 — tense: Defensive, frustrated, strained pitch or clipped articulation.
- 2 — escalated: Shouting, crying, or acute emotional breakdown.
- -1 — discard: Overlapping crosstalk, footsteps/ambient noise, or clipped words too short to judge
## Python setup on Windows

From the project root, use the existing environment directly.

```powershell
.\.venv\Scripts\python.exe --version
```

On another machine, run the following with Python 3.12 to create the environment and install the packages listed in [requirements.txt](requirements.txt).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

PyAV decodes audio from the scene MP4. NumPy and SciPy handle WAV input and signal processing, scikit-learn handles classification and evaluation, and Matplotlib generates plots for the report and demo.
