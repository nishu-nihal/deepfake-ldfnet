from pathlib import Path
import csv

import cv2
import numpy as np
import torch
from PIL import Image

from inference.predict import DeepfakePredictor


PROJECT = Path(__file__).resolve().parents[1]

REAL_DIR = (
    PROJECT / "datasets/ffpp/raw/original_sequences/youtube/c23/videos"
)
FAKE_DIR = (
    PROJECT / "datasets/ffpp/raw/manipulated_sequences/Deepfakes/c23/videos"
)
YUNET_PATH = PROJECT / "face_detection_yunet_2023mar.onnx"
OUTPUT_DIR = PROJECT / "outputs/video_inference_comparison"

MAX_FRAMES = 20


def calculate_metrics(rows, probability_key):
    usable = [r for r in rows if r[probability_key] is not None]

    tp = sum(
        r["label"] == 1 and r[probability_key] >= 0.5 for r in usable
    )
    tn = sum(
        r["label"] == 0 and r[probability_key] < 0.5 for r in usable
    )
    fp = sum(
        r["label"] == 0 and r[probability_key] >= 0.5 for r in usable
    )
    fn = sum(
        r["label"] == 1 and r[probability_key] < 0.5 for r in usable
    )

    accuracy = (tp + tn) / len(usable) if usable else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "videos": len(usable),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def analyze_video(path, label, predictor, detector):
    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        print(f"SKIPPED: Cannot open {path.name}")
        return None

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        capture.release()
        print(f"SKIPPED: No frames in {path.name}")
        return None

    indices = np.linspace(
        0, total_frames - 1, min(MAX_FRAMES, total_frames), dtype=int
    )

    full_scores = []
    face_scores = []
    face_count = 0

    try:
        for index in np.unique(indices):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            success, frame = capture.read()

            if not success:
                continue

            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Full-frame prediction
            full_image = Image.fromarray(rgb)
            full_tensor = predictor.transform(full_image).unsqueeze(0)
            full_tensor = full_tensor.to(predictor.device)

            with torch.inference_mode():
                full_prob = torch.softmax(
                    predictor.model(full_tensor), dim=1
                )[0, 1].item()

            full_scores.append(float(full_prob))

            # Face detection and face-crop prediction
            detector.setInputSize((width, height))
            _, faces = detector.detect(frame)

            if faces is None or len(faces) == 0:
                continue

            face = faces[np.argmax(faces[:, 14])]
            x, y, w, h = map(int, face[:4])

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width, x + w)
            y2 = min(height, y + h)

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            face_image = Image.fromarray(
                cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            )
            face_tensor = predictor.transform(face_image).unsqueeze(0)
            face_tensor = face_tensor.to(predictor.device)

            with torch.inference_mode():
                face_prob = torch.softmax(
                    predictor.model(face_tensor), dim=1
                )[0, 1].item()

            face_scores.append(float(face_prob))
            face_count += 1

    finally:
        capture.release()

    if not full_scores:
        print(f"SKIPPED: No readable frames in {path.name}")
        return None

    return {
        "video": path.name,
        "label": label,
        "full_fake_probability": float(np.mean(full_scores)),
        "face_fake_probability": (
            float(np.mean(face_scores)) if face_scores else None
        ),
        "full_frames": len(full_scores),
        "face_frames": face_count,
    }


def main():
    if not YUNET_PATH.is_file():
        raise FileNotFoundError(f"YuNet model not found: {YUNET_PATH}")

    real_videos = sorted(REAL_DIR.glob("*.mp4"))
    fake_videos = sorted(FAKE_DIR.glob("*.mp4"))

    print(f"Real videos: {len(real_videos)}")
    print(f"Fake videos: {len(fake_videos)}")

    if not real_videos or not fake_videos:
        raise RuntimeError("Real or fake video directory is empty.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading LDFNet predictor...")
    predictor = DeepfakePredictor()

    detector = cv2.FaceDetectorYN.create(
        str(YUNET_PATH),
        "",
        (320, 320),
        0.8,
        0.3,
        5000,
    )

    rows = []
    videos = [(p, 0) for p in real_videos]
    videos += [(p, 1) for p in fake_videos]

    for number, (path, label) in enumerate(videos, start=1):
        print(
            f"\n[{number}/{len(videos)}] "
            f"{'FAKE' if label else 'REAL'}: {path.name}"
        )

        result = analyze_video(path, label, predictor, detector)

        if result is None:
            continue

        rows.append(result)

        print(
            f"Full-frame FAKE: "
            f"{result['full_fake_probability'] * 100:.2f}%"
        )

        if result["face_fake_probability"] is not None:
            print(
                f"Face-crop FAKE: "
                f"{result['face_fake_probability'] * 100:.2f}% "
                f"({result['face_frames']} faces)"
            )
        else:
            print("Face-crop: No usable faces detected")

    if not rows:
        raise RuntimeError("No videos were successfully evaluated.")

    csv_path = OUTPUT_DIR / "per_video_results.csv"

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    full_metrics = calculate_metrics(rows, "full_fake_probability")
    face_metrics = calculate_metrics(rows, "face_fake_probability")

    summary_path = OUTPUT_DIR / "metrics_summary.csv"

    with summary_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Metric", "Full-frame", "Face-crop"])

        for key in (
            "videos", "TP", "TN", "FP", "FN",
            "accuracy", "precision", "recall", "f1"
        ):
            writer.writerow([
                key,
                full_metrics[key],
                face_metrics[key],
            ])

    print("\n========== EVALUATION SUMMARY ==========")

    for name, metrics in (
        ("FULL-FRAME", full_metrics),
        ("FACE-CROP", face_metrics),
    ):
        print(f"\n{name} ({metrics['videos']} videos)")
        print(
            f"Accuracy:  {metrics['accuracy'] * 100:.2f}%\n"
            f"Precision: {metrics['precision'] * 100:.2f}%\n"
            f"Recall:    {metrics['recall'] * 100:.2f}%\n"
            f"F1-score:  {metrics['f1'] * 100:.2f}%"
        )
        print(
            f"TP={metrics['TP']} TN={metrics['TN']} "
            f"FP={metrics['FP']} FN={metrics['FN']}"
        )

    print("\nResults saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
