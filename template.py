import csv

rows = [
    ["clip_id", "filename", "filepath", "label", "label_id", "block_id"]
]

for i in range(138):
    fname = f"clip_{i:04d}.wav"
    fpath = f"raw_clips/{fname}"
    block_id = i // 4
    rows.append([i, fname, fpath, "", "", block_id])

with open("labels_template.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(rows)

print("Generated labels_template.csv")
