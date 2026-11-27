"""Train and validate the Day 2 pitch and energy classifier and majority baseline."""

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .audio_features import FEATURE_NAMES, extract_features


RAVDESS_LABELS = {"01": "neutral", "04": "sad", "05": "angry"}
SCENE_LABELS = {"0": "neutral", "1": "tense", "2": "escalated"}


def ravdess_examples(root: Path) -> list[dict]:
    generator = np.random.default_rng(42)
    # Odd and even RAVDESS actor IDs correspond to male and female actors.
    splits = {}
    for first_actor in (1, 2):
        actors = generator.permutation(np.arange(first_actor, 25, 2))
        splits.update({int(actor): "train" for actor in actors[:8]})
        splits.update({int(actor): "validation" for actor in actors[8:10]})
        splits.update({int(actor): "test" for actor in actors[10:]})

    rows = []
    for actor, split in sorted(splits.items()):
        folder = root / f"Actor_{actor:02d}"
        gender = "male" if actor % 2 else "female"
        grouped_folder = root / gender / folder.name
        if grouped_folder.is_dir():
            folder = grouped_folder
        if not folder.is_dir():
            raise ValueError(f"Missing RAVDESS actor directory {grouped_folder} or {folder}")
        for path in sorted(folder.glob("*.wav")):
            modality, channel, emotion, _, _, _, actor_id = path.stem.split("-")
            if int(actor_id) != actor:
                raise ValueError(f"Actor ID does not match directory for {path}")
            if (modality, channel) == ("03", "01") and emotion in RAVDESS_LABELS:
                rows.append({
                    "segment_id": path.stem,
                    "filepath": path.as_posix(),
                    "group": actor,
                    "split": split,
                    "label": RAVDESS_LABELS[emotion],
                })
    return rows


def scene_examples(labels: Path) -> list[dict]:
    with labels.open(encoding="utf-8-sig", newline="") as file:
        annotations = list(csv.DictReader(file))
    rows = []
    for row in annotations:
        label_id = row["label_id"]
        if label_id in {"-1", ""}:
            continue
        block = int(row["block_id"])
        # Use contiguous blocks so validation and test represent later parts of the scene.
        split = "train" if block < 24 else "validation" if block < 30 else "test"
        rows.append({
            "segment_id": int(row["clip_id"]),
            "filepath": row["filepath"],
            "group": block,
            "split": split,
            "label": SCENE_LABELS[label_id],
        })
    return rows


def evaluate_models(rows: list[dict], features: np.ndarray, labels: list[str], models: dict) -> dict:
    """Fit on the training split and evaluate on validation with a fixed label order."""
    if not rows:
        raise ValueError("No labeled examples found")
    targets = np.array([row["label"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    train = splits == "train"
    validation = splits == "validation"
    if set(targets[train]) != set(labels) or not validation.any():
        raise ValueError("Training must contain every label and validation must contain clips")

    metrics = {
        "label_order": labels,
        "split_counts": {
            split: {label: int(np.sum((splits == split) & (targets == label))) for label in labels}
            for split in ("train", "validation", "test")
        },
        "validation": {},
    }
    for name, model in models.items():
        model.fit(features[train], targets[train])
        predictions = model.predict(features[validation])
        metrics["validation"][name] = {
            "accuracy": accuracy_score(targets[validation], predictions),
            "macro_f1": f1_score(
                targets[validation], predictions, labels=labels, average="macro", zero_division=0
            ),
            "confusion_matrix": confusion_matrix(targets[validation], predictions, labels=labels).tolist(),
        }
    return metrics


def validate_models(rows: list[dict], labels: list[str], output: Path) -> None:
    for row in rows:
        row.update(extract_features(Path(row["filepath"])))

    features = np.array([[row[name] for name in FEATURE_NAMES] for row in rows])
    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "pitch_energy": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
    }
    metrics = evaluate_models(rows, features, labels, models)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "features.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (output / "models.pkl").open("wb") as file:
        pickle.dump({"feature_names": FEATURE_NAMES, "models": models}, file)
    counts = metrics["split_counts"]
    print(f"{output}: {sum(counts['train'].values())} training clips, "
          f"{sum(counts['validation'].values())} validation clips")
    for name, scores in metrics["validation"].items():
        print(f"  {name}: validation macro-F1 {scores['macro_f1']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("ravdess", "scene"))
    parser.add_argument("--ravdess-root", type=Path, default=Path("data/raw/RAVDESS"))
    parser.add_argument("--scene-labels", type=Path, default=Path("labels_dzikra.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/day2"))
    args = parser.parse_args()

    if args.dataset == "ravdess":
        rows = ravdess_examples(args.ravdess_root)
        labels = list(RAVDESS_LABELS.values())
    else:
        rows = scene_examples(args.scene_labels)
        labels = list(SCENE_LABELS.values())
    validate_models(rows, labels, args.output_dir / args.dataset)


if __name__ == "__main__":
    main()
