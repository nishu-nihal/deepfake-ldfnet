
import csv
import random
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "datasets/ffpp/manifests/all_faces.csv"
OUTPUT_DIR = PROJECT_ROOT / "datasets/ffpp/manifests"

SEED = 7

# Keep related source-video pairs together.
# These are the 5 source pairs confirmed in your downloaded dataset.
SOURCE_PAIRS = [
    ("183", "253"),
    ("469", "481"),
    ("585", "599"),
    ("672", "720"),
    ("866", "878"),
]


def main():
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    # Each source pair is assigned as one group.
    groups = SOURCE_PAIRS.copy()
    random.Random(SEED).shuffle(groups)

    train_groups = groups[:3]
    val_groups = groups[3:4]
    test_groups = groups[4:]

    split_for_source = {}
    for split, split_groups in [
        ("train", train_groups),
        ("val", val_groups),
        ("test", test_groups),
    ]:
        for pair in split_groups:
            for source_id in pair:
                split_for_source[source_id] = split

    rows_by_split = defaultdict(list)
    skipped = 0

    with MANIFEST.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            path = Path(row["image_path"])
            parts = path.parts

            # Expected:
            # datasets/ffpp/faces_cropped/real/183/frame.jpg
            # datasets/ffpp/faces_cropped/fake/183_253/frame.jpg
            if len(parts) < 6 or parts[3] not in ("real", "fake"):
                skipped += 1
                continue

            label = int(row["label"])
            folder_name = parts[4]

            if label == 0:
                source_ids = [folder_name]
            else:
                source_ids = folder_name.split("_")

            # A manipulated video is assigned only when both
            # source IDs belong to the same split.
            source_splits = {
                split_for_source.get(source_id)
                for source_id in source_ids
            }

            if None in source_splits or len(source_splits) != 1:
                skipped += 1
                continue

            split = source_splits.pop()
            rows_by_split[split].append(row)

    for split in ("train", "val", "test"):
        output_path = OUTPUT_DIR / f"{split}.csv"
        rows = rows_by_split[split]

        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["image_path", "label"])
            writer.writeheader()
            writer.writerows(rows)

        real_count = sum(int(row["label"]) == 0 for row in rows)
        fake_count = sum(int(row["label"]) == 1 for row in rows)

        print(
            f"{split}: {len(rows)} images | "
            f"real={real_count} | fake={fake_count}"
        )

    print(f"Skipped rows: {skipped}")
    print("Created train.csv, val.csv, and test.csv")


if __name__ == "__main__":
    main()
