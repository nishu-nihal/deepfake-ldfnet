import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

CSV_PATH = Path("outputs/video_inference_comparison/per_video_results.csv")
PAIRS = [
    ("183", "253"),
    ("469", "481"),
    ("585", "599"),
    ("672", "720"),
    ("866", "878"),
]
THRESHOLDS = np.arange(0.25, 0.701, 0.01)

with CSV_PATH.open() as f:
    rows = list(csv.DictReader(f))

for row in rows:
    stem = Path(row["video"]).stem
    row["label"] = int(row["label"])
    row["score"] = float(row["face_fake_probability"])
    row["group"] = next(
        (tuple(sorted(pair)) for pair in PAIRS
         if stem in pair or stem == "_".join(pair)
         or stem == "_".join(reversed(pair))),
        None,
    )

if any(row["group"] is None for row in rows):
    raise RuntimeError("Could not assign every video to a source pair.")

all_predictions = []
print("GROUPED CROSS-VALIDATION: FACE-CROP")
print("Threshold is selected using four training groups only.\n")

for held_out in sorted(set(row["group"] for row in rows)):
    train = [r for r in rows if r["group"] != held_out]
    test = [r for r in rows if r["group"] == held_out]

    best_threshold = max(
        THRESHOLDS,
        key=lambda t: f1_score(
            [r["label"] for r in train],
            [int(r["score"] >= t) for r in train],
            zero_division=0,
        ),
    )

    y_true = [r["label"] for r in test]
    y_pred = [int(r["score"] >= best_threshold) for r in test]
    all_predictions.extend(zip(y_true, y_pred))

    print(
        f"Pair {held_out[0]}-{held_out[1]} | "
        f"threshold={best_threshold:.2f} | "
        f"accuracy={accuracy_score(y_true, y_pred):.2f} | "
        f"precision={precision_score(y_true, y_pred, zero_division=0):.2f} | "
        f"recall={recall_score(y_true, y_pred, zero_division=0):.2f} | "
        f"F1={f1_score(y_true, y_pred, zero_division=0):.2f}"
    )

y_true, y_pred = zip(*all_predictions)

print("\n========== HELD-OUT GROUP RESULTS ==========")
print(f"Videos: {len(y_true)}")
print(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.3f}")
print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.3f}")
print(f"F1-score:  {f1_score(y_true, y_pred, zero_division=0):.3f}")
print("\nExploratory result only: five source pairs are too few for a strong generalization claim.")
