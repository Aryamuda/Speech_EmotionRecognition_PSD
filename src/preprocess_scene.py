"""Prepare the existing scene clips and write a per-clip audio quality report."""

import argparse
import csv
from pathlib import Path
from uuid import uuid4

import numpy as np
import soundfile as sf

from .audio_features import SAMPLE_RATE


PCM_SCALE = 32768
GAIN_DB = -1.0
SHORT_SECONDS = 1.0


def dbfs(amplitude: float) -> float:
    return round(float(20 * np.log10(max(amplitude, 1e-6))), 3)


def prepare_clip(source: Path, destination: Path) -> tuple[np.ndarray, dict]:
    original, sample_rate = sf.read(source, dtype="float64")
    if sample_rate != SAMPLE_RATE or original.ndim != 1 or not original.size:
        raise ValueError(f"Expected a nonempty mono {SAMPLE_RATE} Hz clip at {source}")
    if not np.isfinite(original).all():
        raise ValueError(f"Non-finite audio samples in {source}")

    # Use the same fixed gain for every clip to preserve relative loudness.
    processed = (original - original.mean()) * 10 ** (GAIN_DB / 20)
    quantized = np.rint(processed * PCM_SCALE)
    if quantized.min() < -PCM_SCALE or quantized.max() >= PCM_SCALE:
        raise ValueError(f"The processed waveform exceeds the PCM16 range in {source}")
    pcm = quantized.astype(np.int16)
    processed = pcm / PCM_SCALE
    duration = len(original) / SAMPLE_RATE
    return pcm, {
        "segment_id": int(source.stem.removeprefix("clip_")),
        "source_path": source.as_posix(),
        "processed_path": destination.as_posix(),
        "sample_rate_hz": SAMPLE_RATE,
        "sample_count": len(original),
        "duration_seconds": f"{duration:.6f}",
        "gain_db": GAIN_DB,
        "source_peak_dbfs": dbfs(np.abs(original).max()),
        "processed_peak_dbfs": dbfs(np.abs(processed).max()),
        "source_rms_dbfs": dbfs(np.sqrt(np.mean(original**2))),
        "processed_rms_dbfs": dbfs(np.sqrt(np.mean(processed**2))),
        "source_dc_offset": f"{original.mean():.9f}",
        "processed_dc_offset": f"{processed.mean():.9f}",
        "source_full_scale_samples": int(np.count_nonzero(
            (original <= -1.0) | (original >= (PCM_SCALE - 1) / PCM_SCALE)
        )),
        "under_one_second": duration < SHORT_SECONDS,
    }


def preprocess(input_dir: Path, output_dir: Path) -> None:
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Choose an output directory different from the raw clip directory")
    sources = sorted(input_dir.glob("clip_*.wav"))
    if not sources:
        raise ValueError(f"No numbered WAV clips found in {input_dir}")
    prepared = [prepare_clip(source, output_dir / source.name) for source in sources]
    prepared.sort(key=lambda item: item[1]["segment_id"])
    if len({row["segment_id"] for _, row in prepared}) != len(prepared):
        raise ValueError("Each source clip must have a unique segment ID")
    stale = {path.name for path in output_dir.glob("clip_*.wav")} - {path.name for path in sources}
    if stale:
        raise ValueError(f"Unexpected numbered clips in {output_dir}: {', '.join(sorted(stale))}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.csv"
    manifest.unlink(missing_ok=True)
    run_id = uuid4().hex
    rows = []
    for waveform, row in prepared:
        destination = Path(row["processed_path"])
        temporary = destination.with_suffix(f".{run_id}.tmp")
        try:
            sf.write(temporary, waveform, SAMPLE_RATE, format="WAV", subtype="PCM_16")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        rows.append(row)

    temporary = manifest.with_suffix(f".{run_id}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(manifest)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"Prepared {len(rows)} mono {SAMPLE_RATE} Hz PCM16 WAVs in {output_dir}.")
    print(f"Quality report: {manifest}")
    print(f"Clips under one second: {sum(row['under_one_second'] for row in rows)}")
    print(f"Clips with a full-scale source sample: {sum(row['source_full_scale_samples'] > 0 for row in rows)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("raw_clips"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/raw_clips"))
    args = parser.parse_args()
    preprocess(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
