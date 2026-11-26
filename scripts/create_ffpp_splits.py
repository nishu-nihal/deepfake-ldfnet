import csv
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path("datasets/ffpp_expanded")
PAIR_FILE = ROOT / "manifests" / "ffpp_filelist.json"
FACE_MANIFEST = ROOT / "manifests" / "face_crops.csv"
OUTPUT = ROOT / "manifests" / "expanded_splits.csv"

SEED = 7


def main():
    pairs = json.loads(PAIR_FILE.read_text())[:50]

    # Every original video must belong to exactly one selected pair.
    original_to_pair = {}
    fake_to_pair = {}

    for index, pair in enumerate(pairs):
        a, b = pair
        pair_id = f"pair_{index + 1:03d}"

        for original_id in (a, b):
            if original_id in original_to_pair:
                raise ValueError(
                    f"Original video {original_id} occurs in multiple pairs."
                )
            original_to_pair[original_id] = pair_id

        fake_to_pair[f"{a}_{b}"] = pair_id
        fake_to_pair[f"{b}_{a}"] = pair_id

    if len(original_to_pair) != 100 or len(fake_to_pair) != 100:
        raise ValueError("Expected exactly 100 original and 100 fake IDs.")

    # Assign whole source pairs, never individual frames, to splits.
    shuffled_pairs = [f"pair_{i + 1:03d}" for i in range(len(pairs))]
    random.Random(SEED).shuffle(shuffled_pairs)

    assignments = {}
    for pair_id in shuffled_pairs[:35]:
        assignments[pair_id] = "train"
    for pair_id in shuffled_pairs[35:42]:
        assignments[pair_id] = "val"
    for pair_id in shuffled_pairs[42:]:
        assignments[pair_id] = "test"

    rows = []
    seen_images = set()

    with FACE_MANIFEST.open(newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            label = row["label"]
            video_id = row["source_video_id"]

            if label == "real":
                pair_id = original_to_pair.get(video_id)
            elif label == "fake":
                pair_id = fake_to_pair.get(video_id)
            else:
                raise ValueError(f"Unknown label: {label}")

            if pair_id is None:
                raise ValueError(
                    f"No source pair found for {label} video {video_id}"
                )

            image_path = row["image_path"]
            if image_path in seen_images:
                raise ValueError(f"Duplicate image: {image_path}")
            seen_images.add(image_path)

            rows.append({
                **row,
                "pair_id": pair_id,
                "split": assignments[pair_id],
            })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "image_path", "label", "source_video_id",
        "frame_number", "face_detected", "pair_id", "split",
    ]

    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("Leakage-safe split created:", OUTPUT)
    print("Random seed:", SEED)
    print("Source pairs:", len(pairs))
    print("Total face crops:", len(rows))

    for split in ("train", "val", "test"):
        selected = [r for r in rows if r["split"] == split]
        labels = Counter(r["label"] for r in selected)
        pair_count = len({r["pair_id"] for r in selected})
        print(
            f"{split}: {pair_count} pairs, "
            f"{len(selected)} crops, "
            f"real={labels['real']}, fake={labels['fake']}"
        )


if __name__ == "__main__":
    main()
