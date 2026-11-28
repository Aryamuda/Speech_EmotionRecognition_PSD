"""Evaluate models on the frozen split for the 148 argument cuts."""

import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .argument_split import ASSIGNMENTS, LABELS
from .day2_baseline import RAVDESS_LABELS, ravdess_examples
from .experiments import MODEL_ID, MODEL_REVISION, extract_egemaps, extract_embeddings, make_classifier, metric_bundle
from .audio_features import FEATURE_NAMES, extract_features


CONFIGS = (
    ("majority", None, "majority"),
    ("pitch_energy_logistic", "pitch_energy", "logistic"),
    ("egemaps_logistic", "egemaps", "logistic"),
    ("wavlm_logistic", "wavlm", "logistic"),
    ("egemaps_rbf_svm", "egemaps", "svm"),
)
HEADLINE = ("majority", "pitch_energy_logistic", "wavlm_logistic")
SOURCE_LABELS = tuple(RAVDESS_LABELS.values())
OUTPUT = Path("outputs/argument_experiments")


def load_assignments():
    with ASSIGNMENTS.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != len({row["clip_id"] for row in rows}):
        raise ValueError("Duplicate track IDs in frozen assignments")
    groups = {}
    for row in rows:
        assignment = (row["split"], row["fold"])
        if groups.setdefault(row["exchange"], assignment) != assignment:
            raise ValueError("An exchange crosses assignments")
        row["filepath"] = Path(row["filepath"])
        if not row["filepath"].is_file() or row["label"] not in LABELS:
            raise ValueError(f"Invalid audio path or label for track {row['clip_id']}")
    return rows


def features(rows, representation, cache):
    cache.mkdir(parents=True, exist_ok=True)
    if representation == "wavlm":
        clips = {row["clip_id"]: row["filepath"] for row in rows}
        embeddings = extract_embeddings(clips, OUTPUT / "embedding_cache", Path("outputs/huggingface/hub"))
        return np.stack([embeddings[row["clip_id"]] for row in rows])
    if representation == "egemaps":
        return extract_egemaps(rows, cache / "egemaps.npz")
    matrix = []
    for row in rows:
        path = row["filepath"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cached = cache / f"pitch_energy-{digest}.npy"
        if cached.exists():
            vector = np.load(cached, allow_pickle=False)
        else:
            values = extract_features(path)
            vector = np.array([values[name] for name in FEATURE_NAMES])
            np.save(cached, vector, allow_pickle=False)
        matrix.append(vector)
    return np.stack(matrix)


def neighbor_fractions(ref, labels, query):
    scaling = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    ref_scaled = scaling.fit_transform(ref)
    matcher = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(ref_scaled)
    state = (scaling, matcher, labels)
    return apply_neighbors(state, query), state


def apply_neighbors(state, query):
    scaling, matcher, labels = state
    indices = matcher.kneighbors(scaling.transform(query), return_distance=False)
    neighbors = np.asarray(labels)[indices]
    return np.column_stack([(neighbors == label).mean(axis=1) for label in SOURCE_LABELS])


def classifier(kind):
    if kind == "majority":
        return DummyClassifier(strategy="most_frequent")
    return make_classifier(kind)


def scores(y, predictions):
    result = metric_bundle(y, predictions)
    result["class_counts"] = {label: int(np.sum(y == label)) for label in LABELS}
    for label, count in result["class_counts"].items():
        if not count:
            result["per_class_recall"][label] = None
    return result


def run(models, transfer, final):
    rows = load_assignments()
    development = [row for row in rows if row["split"] == "development"]
    test = [row for row in rows if row["split"] == "test"]
    y = np.array([row["label"] for row in development])
    fold_ids = np.array([row["fold"] for row in development])
    folds = [(fold_ids != fold, fold_ids == fold) for fold in sorted(set(fold_ids) - {""})]
    if folds and ("" in fold_ids or any(set(y[train]) != set(LABELS) for train, _ in folds)):
        raise ValueError("Invalid development folds")
    if final and (not transfer or set(models) != set(HEADLINE)):
        raise ValueError("Final scoring requires transfer comparison and the three headline models")
    if final and (OUTPUT / "final.json").exists():
        raise FileExistsError("Final holdout report already exists")

    reference = []
    if transfer:
        reference = [
            {**row, "clip_id": row["segment_id"], "filepath": Path(row["filepath"])}
            for row in ravdess_examples(Path("data/raw/RAVDESS")) if row["split"] == "train"
        ]
    matrices, reports, prediction_rows, fitted = {}, {}, [], {}
    test_predictions = []
    for name, representation, kind in CONFIGS:
        if name not in models:
            continue
        print(f"Running {name}", flush=True)
        if representation is None:
            x = np.zeros((len(development), 1))
        else:
            if representation not in matrices:
                matrices[representation] = features(development, representation, OUTPUT / "feature_cache")
            x = matrices[representation]
        variants = {"audio_only": x}
        neighbor_state = None
        if transfer and kind == "logistic" and folds:
            ref = features(reference, representation, OUTPUT / "reference_cache")
            neighbor_features, neighbor_state = neighbor_fractions(ref, [row["label"] for row in reference], x)
            variants["ravdess_neighbors"] = np.column_stack((x, neighbor_features))
        results = {}
        for variant, matrix in variants.items():
            if not folds:
                results[variant] = None
                continue
            predictions = np.empty(len(y), dtype=y.dtype)
            for train, valid in folds:
                model = classifier(kind).fit(matrix[train], y[train])
                predictions[valid] = model.predict(matrix[valid])
            results[variant] = scores(y, predictions)
            prediction_rows.extend((name, variant, row["clip_id"], row["fold"], row["label"], prediction)
                                   for row, prediction in zip(development, predictions, strict=True))
        selected = "audio_only"
        if ("ravdess_neighbors" in results
                and results["ravdess_neighbors"]["macro_f1"] > results["audio_only"]["macro_f1"]):
            selected = "ravdess_neighbors"
        reports[name] = {"selected": selected, "development": results}
        if final:
            model = classifier(kind).fit(variants[selected], y)
            fitted[name] = {"classifier": model, "representation": representation,
                            "neighbors": neighbor_state if selected == "ravdess_neighbors" else None}

    if final:
        test_labels = np.array([row["label"] for row in test])
        for name, state in fitted.items():
            representation = state["representation"]
            matrix = (features(test, representation, OUTPUT / "feature_cache")
                      if representation else np.zeros((len(test), 1)))
            if state["neighbors"] is not None:
                matrix = np.column_stack((matrix, apply_neighbors(state["neighbors"], matrix)))
            predictions = state["classifier"].predict(matrix)
            reports[name]["test"] = scores(test_labels, predictions)
            test_predictions.extend((name, row["clip_id"], row["label"], prediction)
                                    for row, prediction in zip(test, predictions, strict=True))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = "final" if final else ("development_" + ("transfer_" if transfer else "") + "_".join(models))
    with (OUTPUT / f"{stem}_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("model", "clip_id", "label", "prediction") if final
                        else ("model", "variant", "clip_id", "fold", "label", "prediction"))
        writer.writerows(test_predictions if final else prediction_rows)
    if final:
        with (OUTPUT / "models.pkl").open("wb") as file:
            pickle.dump({"models": fitted, "label_order": LABELS, "reference_label_order": SOURCE_LABELS,
                         "pitch_features": FEATURE_NAMES, "wavlm": f"{MODEL_ID}@{MODEL_REVISION}"}, file)
    report = {"folds": len(folds), "split_manifest_sha256": hashlib.sha256(ASSIGNMENTS.read_bytes()).hexdigest(),
              "models": reports}
    (OUTPUT / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=[name for name, _, _ in CONFIGS], required=True)
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    run(args.models, args.transfer, args.final)


if __name__ == "__main__":
    main()
