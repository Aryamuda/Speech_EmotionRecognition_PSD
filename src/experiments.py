"""Compare scene representations on the existing block-based split."""

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .audio_features import FEATURE_NAMES, extract_features
MODEL_ID = "microsoft/wavlm-large"
MODEL_REVISION = "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"


def extract_embeddings(*args, **kwargs):
    """Load the heavy Transformers stack only when embedding extraction starts."""
    from .wavlm_scene import extract_embeddings as implementation
    return implementation(*args, **kwargs)

LABELS = ("neutral", "tense", "escalated")


def read_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        raw = list(csv.DictReader(handle))
    required = {"clip_id", "filepath", "label_id", "block_id"}
    missing = required - (set(raw[0]) if raw else set())
    if missing:
        raise ValueError(f"{path} missing required columns: {', '.join(sorted(missing))}")
    ids = set()
    rows = []
    for row in raw:
        clip_id = int(row["clip_id"])
        label_id = row["label_id"].strip()
        split_id = int(row["block_id"])
        if clip_id in ids:
            raise ValueError(f"Duplicate clip_id {clip_id}")
        ids.add(clip_id)
        if label_id in {"-1", ""}:
            continue
        label_map = {"0": "neutral", "1": "tense", "2": "escalated"}
        if label_id not in label_map:
            raise ValueError(f"clip {clip_id}: unsupported label_id {label_id!r}")
        split = "train" if split_id < 24 else "validation" if split_id < 30 else "test"
        path_value = Path(row["filepath"])
        if not path_value.is_absolute():
            path_value = path.parent / path_value
        if not path_value.is_file():
            raise FileNotFoundError(
                f"Audio for clip_id {clip_id} is missing: {path_value}. "
                "This manifest references the legacy clip_#### WAVs; the current workspace contains "
                "PSD-Track*.wav files, which cannot be mapped to old clip IDs automatically."
            )
        rows.append({**row, "clip_id": clip_id, "filepath": path_value,
                     "label": label_map[label_id], "split": split, "group": split_id})
    return rows


def metric_bundle(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    recalls = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class_recall": dict(zip(LABELS, recalls.tolist())),
        "confusion_matrix": matrix.tolist(),
        "escalated_as_tense": int(matrix[2, 1]),
        "escalated_identified": int(matrix[2, 2]),
    }


def make_classifier(kind: str):
    prep = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
    if kind == "logistic":
        estimator = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    elif kind == "svm":
        estimator = SVC(C=1.0, gamma="scale", kernel="rbf", class_weight="balanced")
    else:
        raise ValueError(kind)
    return make_pipeline(*prep, estimator)


def evaluate_validation(x_train: np.ndarray, y_train: np.ndarray, x_valid: np.ndarray,
                        y_valid: np.ndarray, kind: str) -> tuple[dict, object]:
    model = (make_pipeline(DummyClassifier(strategy="most_frequent")) if kind == "majority"
             else make_classifier(kind))
    model.fit(x_train, y_train)
    return metric_bundle(y_valid, model.predict(x_valid)), model


def features_from_audio(rows: list[dict], cache_dir: Path, model_cache: Path) -> dict[str, np.ndarray]:
    pitch_x = None
    feature_file = Path("outputs/baseline/scene/features.csv")
    if feature_file.is_file():
        with feature_file.open(encoding="utf-8-sig", newline="") as handle:
            cached_rows = {int(r["segment_id"]): r for r in csv.DictReader(handle)}
        if set(r["clip_id"] for r in rows).issubset(cached_rows):
            pitch_x = np.asarray([[float(cached_rows[r["clip_id"]][name]) for name in FEATURE_NAMES]
                                  for r in rows], dtype=float)
            print(f"Reusing pitch/energy features from {feature_file}.")
    if pitch_x is None:
        pitch = [extract_features(row["filepath"]) for row in rows]
        pitch_x = np.asarray([[r[name] for name in FEATURE_NAMES] for r in pitch], dtype=float)
    clips = {r["clip_id"]: r["filepath"] for r in rows}
    embeddings = None
    old_embeddings = Path("outputs/baseline/wavlm_scene/embeddings.npz")
    if old_embeddings.is_file():
        with np.load(old_embeddings, allow_pickle=False) as cache:
            if set(clips).issubset(set(cache["segment_ids"].tolist())):
                lookup = dict(zip(cache["segment_ids"].tolist(), cache["embeddings"], strict=True))
                embeddings = {clip_id: lookup[clip_id] for clip_id in clips}
                print(f"Reusing {len(embeddings)} cached WavLM embeddings from {old_embeddings}.")
    if embeddings is None:
        embeddings = extract_embeddings(clips, cache_dir, model_cache)
    wavlm_x = np.stack([embeddings[r["clip_id"]] for r in rows])
    return {"pitch_energy": pitch_x, "wavlm": wavlm_x}


def extract_egemaps(rows: list[dict], cache_path: Path) -> np.ndarray:
    """Extract openSMILE eGeMAPSv02 Functionals once and cache by file identity."""
    try:
        import opensmile
    except ImportError:
        raise RuntimeError("eGeMAPS comparison requires the 'opensmile' package; install it with uv add opensmile") from None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    paths = [Path(r["filepath"]) for r in rows]
    signature = [(r.get("clip_id", r.get("segment_id")), str(path), path.stat().st_size,
                  path.stat().st_mtime_ns) for r, path in zip(rows, paths, strict=True)]
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            if cache["signature"].tolist() == [json.dumps(x) for x in signature]:
                return cache["features"]
    features = smile.process_files([str(path) for path in paths]).to_numpy(dtype=np.float64)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("openSMILE eGeMAPS returned invalid features")
    np.savez_compressed(cache_path, signature=np.asarray([json.dumps(x) for x in signature]), features=features)
    return features


def run(args) -> None:
    rows = read_manifest(args.manifest)
    if not rows:
        raise ValueError("No labeled rows found in the selected block range")
    y = np.asarray([r["label"] for r in rows])
    train = np.asarray([r["split"] == "train" for r in rows])
    valid = np.asarray([r["split"] == "validation" for r in rows])
    test = np.asarray([r["split"] == "test" for r in rows])
    if not train.any() or not valid.any() or set(y[train]) != set(LABELS):
        raise ValueError("Existing split must have train and validation rows, with all labels in train")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    matrices = features_from_audio(rows, out / "embedding_cache", args.model_cache)
    matrices["egemaps"] = extract_egemaps(rows, out / "feature_cache" / "scene_egemaps.npz")

    results, selected, final_models = {}, {}, {}
    configs = [("majority", None, "majority"),
               ("pitch_energy_logistic", "pitch_energy", "logistic"),
               ("egemaps_logistic", "egemaps", "logistic"),
               ("wavlm_logistic", "wavlm", "logistic"),
               ("egemaps_rbf_svm", "egemaps", "svm")]
    if "egemaps" not in matrices:
        configs = [c for c in configs if c[1] != "egemaps"]
    for name, representation, kind in configs:
        if kind == "majority":
            x = np.zeros((len(rows), 1))
            model_factory = lambda: make_pipeline(DummyClassifier(strategy="most_frequent"))
        else:
            x = matrices[representation]
            model_factory = lambda kind=kind: make_classifier(kind)
        base_score, _ = evaluate_validation(x[train], y[train], x[valid], y[valid], kind)
        results[name] = {"validation": base_score}
        selected[name] = "base"
        final_x = x
        final_train = train | valid
        model = model_factory().fit(final_x[final_train], y[final_train])
        final_models[name] = model
        if test.any():
            results[name]["test"] = metric_bundle(y[test], model.predict(final_x[test]))

    counts = {split: {label: int(np.sum((np.asarray([r["split"] for r in rows]) == split) & (y == label)))
                      for label in LABELS} for split in ("train", "validation", "test")}
    report = {"label_order": LABELS, "split_counts": counts, "models": results,
              "wavlm": {"checkpoint": MODEL_ID, "revision": MODEL_REVISION}}
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (out / "models.pkl").open("wb") as handle:
        pickle.dump({"models": final_models, "selected_variants": selected,
                     "wavlm_checkpoint": f"{MODEL_ID}@{MODEL_REVISION}"}, handle)
    print(f"Wrote grouped-CV comparison and held-out test report to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("labels_dzikra.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--model-cache", type=Path, default=Path("outputs/huggingface/hub"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
