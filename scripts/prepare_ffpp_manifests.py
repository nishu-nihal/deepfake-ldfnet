import csv
from collections import Counter
from pathlib import Path

ROOT = Path("datasets/ffpp_expanded")
SOURCE = ROOT / "manifests" / "expanded_splits.csv"
OUTPUT = ROOT / "manifests"

LABELS = {"real": 0, "fake": 1}
SPLITS = ("train", "val", "test")


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    with SOURCE.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for split in SPLITS:
        selected = [row for row in rows if row["split"] == split]
        destination = OUTPUT / f"ffpp_{split}.csv"
        counts = Counter()

        with destination.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "label"])

            for row in selected:
                label = row["label"]
                if label not in LABELS:
                    raise ValueError(f"Unknown label: {label}")

                image_path = Path(row["image_path"])
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)

                writer.writerow([str(image_path), LABELS[label]])
                counts[label] += 1

        print(
            f"{split}: {len(selected)} samples | "
            f"real={counts['real']} | fake={counts['fake']} | "
            f"saved={destination}"
        )


if __name__ == "__main__":
    main()
