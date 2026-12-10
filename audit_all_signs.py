import json
import os
from collections import Counter

DATASET_DIR = "isl_dataset"
CLASS_MAP_PATH = "model_data_v3/class_mapping.json"
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv")


def load_current_classes(path: str) -> set[str]:
    with open(path, "r") as f:
        mapping = json.load(f)
    first_val = next(iter(mapping.values()))
    if isinstance(first_val, int):
        return set(mapping.keys())
    return set(mapping.values())


def detect_source(filename: str) -> str:
    upper = filename.upper()
    if "ISL500" in upper:
        return "ISL500"
    if "INCLUDE" in upper:
        return "INCLUDE"
    if "CISLR" in upper:
        return "CISLR"
    if "ISLRTC" in upper:
        return "ISLRTC"
    return "OTHER"


def main():
    current_classes = load_current_classes(CLASS_MAP_PATH)

    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError(f"Directory not found: {DATASET_DIR}")

    rows = []
    for entry in sorted(os.listdir(DATASET_DIR)):
        class_dir = os.path.join(DATASET_DIR, entry)
        if not os.path.isdir(class_dir) or entry.startswith("."):
            continue

        videos = [f for f in os.listdir(class_dir) if f.lower().endswith(VIDEO_EXTS)]
        if not videos:
            continue

        src_counts = Counter(detect_source(v) for v in videos)
        status = "CURRENT" if entry in current_classes else "NEW"
        rows.append((status, entry, len(videos), src_counts))

    # Show NEW classes first, then CURRENT classes
    rows.sort(key=lambda r: (0 if r[0] == "NEW" else 1, -r[2], r[1]))

    print(f"{'Status':<8} {'Word':<18} {'Total':>5}  {'ISL500':>6} {'INCL':>5} {'CISLR':>5} {'ISLRTC':>6}")
    print("-" * 62)

    new_ready = 0
    new_low = 0
    for status, word, total, sc in rows:
        flag = ""
        if status == "NEW":
            if total >= 8:
                new_ready += 1
            else:
                new_low += 1
                flag = "  <-- low data"
        print(
            f"{status:<8} {word:<18} {total:>5}  "
            f"{sc['ISL500']:>6} {sc['INCLUDE']:>5} {sc['CISLR']:>5} {sc['ISLRTC']:>6}{flag}"
        )

    print("-" * 62)
    print(f"Total word folders found: {len(rows)}")
    print(f"NEW words with >= 8 videos: {new_ready} | NEW words with < 8 videos: {new_low}")


if __name__ == "__main__":
    main()