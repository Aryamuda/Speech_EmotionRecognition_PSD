"""Freeze the new-cut holdout and development folds from source timestamps."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


LABELS = ("neutral", "tense", "escalated")
ASSIGNMENTS = Path("data/annotations/argument_split.csv")
PAUSE_SECONDS = 2.0


def build_split() -> None:
    with Path("labels.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["label_id"] not in ("", "-1")]
    rows.sort(key=lambda row: (float(row["start_seconds"]), int(row["clip_id"])))
    if len({row["clip_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate clip IDs")
    group, latest_end = 0, float("-inf")
    boundaries = []
    for index, row in enumerate(rows):
        start, end = float(row["start_seconds"]), float(row["end_seconds"])
        if end <= start or not Path(row["filepath"]).is_file():
            raise ValueError(f"Check source times and audio for track {row['clip_id']}")
        if start - latest_end >= PAUSE_SECONDS:
            group += 1
            if index:
                boundaries.append(index)
        latest_end = max(latest_end, end)
        row.update(exchange=str(group), label=LABELS[int(row["label_id"])], split="development", fold="")
    boundary = min(boundaries, key=lambda index: (abs(index - 0.8 * len(rows)), index))
    development, test = rows[:boundary], rows[boundary:]
    for row in test:
        row["split"] = "test"

    y = np.array([row["label"] for row in development])
    groups = np.array([row["exchange"] for row in development])
    if set(y) != set(LABELS):
        raise ValueError("Chronological development set must contain all three classes")
    for n_folds in (3, 2):
        for seed in range(100):
            splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            folds = list(splitter.split(np.zeros(len(y)), y, groups))
            if all(len(valid) and set(y[train]) == set(LABELS) for train, valid in folds):
                for fold, (_, valid) in enumerate(folds):
                    for index in valid:
                        development[index]["fold"] = str(fold)
                break
        else:
            continue
        break

    ASSIGNMENTS.parent.mkdir(exist_ok=True)
    with ASSIGNMENTS.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for subset in (development, test):
        print(subset[0]["split"], len(subset), Counter(row["label"] for row in subset))
    print(f"Holdout begins at {test[0]['start_seconds']} seconds; folds:", Counter(row["fold"] for row in development))


if __name__ == "__main__":
    build_split()
