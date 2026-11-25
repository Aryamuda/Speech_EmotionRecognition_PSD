"""Generate a blank per-listener labeling sheet from the scene manifest."""

import argparse
import csv
from pathlib import Path


FIELDS = (
    "clip_id", "filename", "filepath", "label", "label_id", "block_id",
    "start_seconds", "end_seconds", "speaker",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", type=Path, default=Path("data/annotations/scene_segments.csv"))
    parser.add_argument("--output", type=Path, default=Path("labels_template.csv"))
    args = parser.parse_args()

    if args.output.exists():
        with args.output.open(encoding="utf-8-sig", newline="") as file:
            if any(row.get("label") or row.get("label_id") for row in csv.DictReader(file)):
                parser.error(f"{args.output} contains labels. Choose a different output file.")

    with args.segments.open(encoding="utf-8-sig", newline="") as file:
        rows = [
            {
                "clip_id": row["segment_id"],
                "filename": Path(row["filepath"]).name,
                "filepath": row["filepath"],
                "block_id": int(row["segment_id"]) // 4,
                "start_seconds": row["start_seconds"],
                "end_seconds": row["end_seconds"],
                "speaker": row["speaker"],
            }
            for row in csv.DictReader(file)
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} blank label rows to {args.output}.")


if __name__ == "__main__":
    main()
