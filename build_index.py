
import json
import csv
from pathlib import Path

ROOT = Path("isl_dataset")
OUTPUT = Path("dataset_index.csv")

rows = []

for json_file in ROOT.rglob("*.json"):

    # Ignore Hugging Face cache files
    if ".cache" in json_file.parts:
        continue

    try:
        data = json.loads(json_file.read_text())

        video_file = json_file.with_suffix(".mp4")

        if not video_file.exists():
            continue

        rows.append({
            "video": str(video_file),
            "word": data.get("normalized_word", ""),
            "original_label": data.get("original_label", ""),
            "source": data.get("dataset", ""),
            "signer": data.get("signer", ""),
            "fps": data.get("fps", ""),
            "duration": data.get("duration", ""),
            "license": data.get("license", ""),
            "review_status": data.get("review_status", "")
        })

    except Exception as error:
        print("Skipping:", json_file, error)

if rows:
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

print("Index created:", OUTPUT)
print("Total indexed videos:", len(rows))
