"""Train a scene emotion classifier directly from WavLM Large embeddings."""

import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import Wav2Vec2FeatureExtractor, WavLMModel

from .audio_features import SAMPLE_RATE, load_waveform
from .day2_baseline import SCENE_LABELS, evaluate_models, scene_examples


MODEL_ID = "microsoft/wavlm-large"
MODEL_REVISION = "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"
POOLING = "last_hidden_state_mean_std"
EMBEDDING_SIZE = 2048


@torch.inference_mode()
def embed_clip(path: Path, processor: Wav2Vec2FeatureExtractor, encoder: WavLMModel) -> np.ndarray:
    """Summarize the final WavLM frames of a single, unpadded clip."""
    waveform = load_waveform(path)
    if waveform.size < 400:
        raise ValueError(f"{path} is too short for WavLM after resampling to {SAMPLE_RATE} Hz")
    inputs = processor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    frames = encoder(**inputs.to(encoder.device)).last_hidden_state[0]
    return torch.cat((frames.mean(dim=0), frames.std(dim=0, correction=0))).cpu().numpy()


def extract_embeddings(clips: dict[int, Path], cache: Path, model_cache: Path) -> dict[int, np.ndarray]:
    cache.mkdir(parents=True, exist_ok=True)
    embeddings = {}
    encoder = None
    for index, (clip_id, path) in enumerate(clips.items(), start=1):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cached = cache / f"{MODEL_REVISION}-{POOLING}-{digest}.npy"
        if cached.exists():
            embedding = np.load(cached, allow_pickle=False)
        else:
            if encoder is None:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                print(f"Loading {MODEL_ID} on {device}.", flush=True)
                processor = Wav2Vec2FeatureExtractor.from_pretrained(
                    MODEL_ID, revision=MODEL_REVISION, cache_dir=model_cache
                )
                encoder = WavLMModel.from_pretrained(
                    MODEL_ID, revision=MODEL_REVISION, cache_dir=model_cache, use_safetensors=False
                ).to(device).eval().requires_grad_(False)
            embedding = embed_clip(path, processor, encoder)

        if embedding.shape != (EMBEDDING_SIZE,) or not np.isfinite(embedding).all():
            raise ValueError(f"Invalid WavLM embedding for {path}")
        if not cached.exists():
            temporary = cached.with_suffix(f".{uuid4().hex}.tmp")
            try:
                with temporary.open("wb") as file:
                    np.save(file, embedding, allow_pickle=False)
                temporary.replace(cached)
            finally:
                temporary.unlink(missing_ok=True)
        embeddings[clip_id] = embedding
        if index == 1 or index % 10 == 0 or index == len(clips):
            print(f"Embeddings ready for {index}/{len(clips)} clips.", flush=True)
    return embeddings


def train_scene(clips: dict[int, Path], labels_path: Path, output: Path, model_cache: Path) -> None:
    rows = scene_examples(labels_path)
    if not rows:
        raise ValueError(f"No labeled clips found in {labels_path}")
    ids = [row["segment_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Scene label IDs must be unique")
    for row in rows:
        clip = clips.get(row["segment_id"])
        if clip is None or clip.name != Path(row["filepath"]).name:
            raise ValueError(f"No matching audio file for labeled clip {row['segment_id']}")

    embeddings = extract_embeddings(clips, output / "embedding_cache", model_cache)
    features = np.stack([embeddings[clip_id] for clip_id in ids])
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000),
    )
    models = {"majority": DummyClassifier(strategy="most_frequent"), "wavlm_large": model}
    labels = list(SCENE_LABELS.values())
    metrics = evaluate_models(rows, features, labels, models)
    model_info = {
        "checkpoint": MODEL_ID,
        "revision": MODEL_REVISION,
        "pooling": POOLING,
        "sample_rate": SAMPLE_RATE,
        "embedding_size": EMBEDDING_SIZE,
    }

    np.savez_compressed(
        output / "embeddings.npz", segment_ids=np.array(list(embeddings)),
        embeddings=np.stack(list(embeddings.values())),
    )
    with (output / "classifier.pkl").open("wb") as file:
        pickle.dump({"encoder": model_info, "label_order": labels, "classifier": model}, file)
    (output / "metrics.json").write_text(
        json.dumps({"encoder": model_info, **metrics}, indent=2) + "\n", encoding="utf-8"
    )

    validation_rows = [row for row in rows if row["split"] == "validation"]
    validation_features = np.stack([embeddings[row["segment_id"]] for row in validation_rows])
    predictions = model.predict(validation_features)
    with (output / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("segment_id", "label", "prediction"))
        writer.writerows(
            (row["segment_id"], row["label"], predicted)
            for row, predicted in zip(validation_rows, predictions, strict=True)
        )
    for name, scores in metrics["validation"].items():
        print(f"{name}: validation macro-F1 {scores['macro_f1']:.3f}, "
              f"accuracy {scores['accuracy']:.3f}")
    print(f"Wrote embeddings, classifier, and validation results to {output}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips-dir", type=Path, default=Path("raw_clips"))
    parser.add_argument("--labels", type=Path, default=Path("labels_dzikra.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/day2/wavlm_scene"))
    parser.add_argument("--model-cache", type=Path, default=Path("outputs/huggingface/hub"))
    args = parser.parse_args()

    paths = list(args.clips_dir.glob("clip_*.wav"))
    clips = dict(sorted((int(path.stem.removeprefix("clip_")), path) for path in paths))
    if not clips or len(clips) != len(paths):
        parser.error(f"Expected numerically named WAVs with unique clip IDs in {args.clips_dir}")
    train_scene(clips, args.labels, args.output_dir, args.model_cache)


if __name__ == "__main__":
    main()
