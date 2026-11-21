
import csv
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "datasets" / "ffpp" / "faces_cropped"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "ffpp" / "manifests"

SEED = 7


def main():
    random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    # 0 = Real, 1 = Fake
    for folder_name, label in [("real", 0), ("fake", 1)]:
        folder = DATA_DIR / folder_name

        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")

        for image_path in sorted(folder.rglob("*.jpg")):
            relative_path = image_path.relative_to(PROJECT_ROOT)
            records.append((relative_path, label))

    if not records:
        raise RuntimeError(f"No JPG images found in {DATA_DIR}")

    random.shuffle(records)

    output_path = OUTPUT_DIR / "all_faces.csv"

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "label"])
        for image_path, label in records:
            writer.writerow([str(image_path), label])

    real_count = sum(label == 0 for _, label in records)
    fake_count = sum(label == 1 for _, label in records)

    print(f"Manifest created: {output_path}")
    print(f"Total images: {len(records)}")
    print(f"Real (0): {real_count}")
    print(f"Fake (1): {fake_count}")


if __name__ == "__main__":
    main()
