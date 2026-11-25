"""Recover video-relative timestamps for the existing numbered scene clips."""

import argparse
import csv
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from scipy import signal

from .audio_features import SAMPLE_RATE


def decode_scene(path: Path) -> np.ndarray:
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
    with av.open(str(path)) as container:
        chunks = [
            result.to_ndarray().ravel()
            for frame in container.decode(audio=0)
            for result in resampler.resample(frame)
        ]
    chunks.extend(frame.to_ndarray().ravel() for frame in resampler.resample(None))
    return np.concatenate(chunks)


def locate_clip(scene: np.ndarray, clip: np.ndarray, earliest: int) -> int:
    reference = clip.copy()
    reference -= reference.mean()
    reference_norm = np.linalg.norm(reference)
    if not reference_norm:
        raise ValueError("A silent clip cannot be matched to a unique location")
    nearby_end = min(len(scene), earliest + 30 * SAMPLE_RATE)
    for end in dict.fromkeys((nearby_end, len(scene))):
        window = scene[earliest:end]
        if len(window) < len(clip):
            continue
        correlation = signal.correlate(window, reference, mode="valid", method="fft")
        length = len(clip)
        sums = np.r_[0.0, np.cumsum(window, dtype=np.float64)]
        powers = np.r_[0.0, np.cumsum(window**2, dtype=np.float64)]
        variance = powers[length:] - powers[:-length] - (sums[length:] - sums[:-length]) ** 2 / length
        scores = correlation / (reference_norm * np.sqrt(np.maximum(variance, 1e-9)))
        offset = int(scores.argmax())
        if scores[offset] >= 0.995:
            return earliest + offset
    raise ValueError("The clip does not match the source waveform in chronological order")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--clips", type=Path, default=Path("raw_clips"))
    parser.add_argument("--output", type=Path, default=Path("data/annotations/scene_segments.csv"))
    args = parser.parse_args()

    paths = sorted(args.clips.glob("clip_*.wav"), key=lambda path: int(path.stem.split("_")[1]))
    if not paths:
        parser.error(f"No scene clips found in {args.clips}")
    scene = decode_scene(args.video)
    segments = []
    previous_end = 0
    for path in paths:
        clip, rate = sf.read(path, dtype="float32")
        if rate != SAMPLE_RATE or clip.ndim != 1 or not clip.size:
            raise ValueError(f"Expected a nonempty mono {SAMPLE_RATE} Hz clip at {path}")
        try:
            start = locate_clip(scene, clip, previous_end)
        except ValueError as error:
            raise ValueError(f"Could not align {path}") from error
        previous_end = start + len(clip)
        segments.append({
            "segment_id": int(path.stem.split("_")[1]),
            "start_seconds": f"{start / SAMPLE_RATE:.6f}",
            "end_seconds": f"{previous_end / SAMPLE_RATE:.6f}",
            "speaker": "",
            "filepath": path.as_posix(),
        })

    if args.output.exists():
        with args.output.open(encoding="utf-8", newline="") as file:
            previous = {row["segment_id"]: row for row in csv.DictReader(file)}
        for segment in segments:
            row = previous.get(str(segment["segment_id"]))
            if row and row["filepath"] == segment["filepath"]:
                segment["speaker"] = row["speaker"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(segments[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(segments)
    print(f"Aligned {len(segments)} clips. Wrote {args.output}.")


if __name__ == "__main__":
    main()
