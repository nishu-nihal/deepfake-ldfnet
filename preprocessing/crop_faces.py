
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_ROOT / "datasets" / "ffpp" / "faces"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "ffpp" / "faces_cropped"

MODEL_PATH = PROJECT_ROOT / "models" / "face_detector.tflite"

IMAGE_SIZE = 256
MARGIN = 0.20  # Add 20% padding around the detected face


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Face detector model not found: {MODEL_PATH}")

    options = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        min_detection_confidence=0.5,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total = 0
    saved = 0
    no_face = 0
    unreadable = 0

    with vision.FaceDetector.create_from_options(options) as detector:
        for label in ("real", "fake"):
            label_dir = INPUT_DIR / label

            if not label_dir.exists():
                print(f"Skipping missing folder: {label_dir}")
                continue

            for image_path in sorted(label_dir.rglob("*.jpg")):
                total += 1

                image = cv2.imread(str(image_path))
                if image is None:
                    unreadable += 1
                    continue

                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )

                result = detector.detect(mp_image)

                if not result.detections:
                    no_face += 1
                    continue

                # Use the most prominent detection (highest confidence).
                detection = max(
                    result.detections,
                    key=lambda d: d.categories[0].score
                    if d.categories else 0.0,
                )

                box = detection.bounding_box
                height, width = image.shape[:2]

                pad_x = int(box.width * MARGIN)
                pad_y = int(box.height * MARGIN)

                x1 = max(0, box.origin_x - pad_x)
                y1 = max(0, box.origin_y - pad_y)
                x2 = min(width, box.origin_x + box.width + pad_x)
                y2 = min(height, box.origin_y + box.height + pad_y)

                if x2 <= x1 or y2 <= y1:
                    no_face += 1
                    continue

                face = image[y1:y2, x1:x2]
                face = cv2.resize(
                    face,
                    (IMAGE_SIZE, IMAGE_SIZE),
                    interpolation=cv2.INTER_AREA,
                )

                # Preserve label and source-video folder structure.
                relative_path = image_path.relative_to(INPUT_DIR)
                output_path = OUTPUT_DIR / relative_path
                output_path.parent.mkdir(parents=True, exist_ok=True)

                if cv2.imwrite(str(output_path), face):
                    saved += 1

                if total % 25 == 0:
                    print(
                        f"Processed {total} | Saved {saved} | "
                        f"No face {no_face} | Unreadable {unreadable}"
                    )

    print("\nFace-cropping summary")
    print(f"Frames checked: {total}")
    print(f"Face crops saved: {saved}")
    print(f"No face detected: {no_face}")
    print(f"Unreadable frames: {unreadable}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
