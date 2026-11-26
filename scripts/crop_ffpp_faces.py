import csv
from pathlib import Path

import cv2

ROOT = Path("datasets/ffpp_expanded")
INPUT = ROOT / "frames"
OUTPUT = ROOT / "faces"
MANIFEST = ROOT / "manifests" / "face_crops.csv"
MODEL = Path("face_detection_yunet_2023mar.onnx")

IMAGE_SIZE = 256
DETECTION_THRESHOLD = 0.7
PADDING = 0.20

def main():
    if not MODEL.exists():
        raise FileNotFoundError(f"YuNet model not found: {MODEL}")

    detector = cv2.FaceDetectorYN.create(
        str(MODEL), "", (320, 320),
        score_threshold=DETECTION_THRESHOLD,
        nms_threshold=0.3,
        top_k=5000,
    )

    total = 0
    detected = 0
    failed = 0

    with MANIFEST.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "image_path", "label", "source_video_id",
            "frame_number", "face_detected"
        ])

        for label in ("real", "fake"):
            source_dir = INPUT / label
            output_dir = OUTPUT / label
            output_dir.mkdir(parents=True, exist_ok=True)

            images = sorted(source_dir.glob("*.jpg"))
            print(f"\nProcessing {label}: {len(images)} frames")

            for index, image_path in enumerate(images, start=1):
                image = cv2.imread(str(image_path))
                if image is None:
                    failed += 1
                    continue

                height, width = image.shape[:2]
                detector.setInputSize((width, height))
                _, faces = detector.detect(image)

                total += 1
                if faces is None or len(faces) == 0:
                    failed += 1
                    continue

                # Select the largest detected face.
                face = max(faces, key=lambda f: f[2] * f[3])
                x, y, w, h = face[:4]

                pad_x = int(w * PADDING)
                pad_y = int(h * PADDING)

                x1 = max(0, int(x) - pad_x)
                y1 = max(0, int(y) - pad_y)
                x2 = min(width, int(x + w) + pad_x)
                y2 = min(height, int(y + h) + pad_y)

                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    failed += 1
                    continue

                crop = cv2.resize(
                    crop, (IMAGE_SIZE, IMAGE_SIZE),
                    interpolation=cv2.INTER_AREA
                )

                output_path = output_dir / image_path.name
                if not cv2.imwrite(str(output_path), crop):
                    failed += 1
                    continue

                detected += 1
                writer.writerow([
                    str(output_path),
                    label,
                    image_path.stem.split("_frame_")[0],
                    image_path.stem.split("_frame_")[-1],
                    1,
                ])

                if index % 100 == 0 or index == len(images):
                    print(
                        f"\r{label}: {index}/{len(images)} | "
                        f"faces saved: {detected} | failures: {failed}",
                        end="", flush=True
                    )

            print()

    print("\nFace cropping complete.")
    print(f"Frames processed: {total}")
    print(f"Face crops saved: {detected}")
    print(f"Detection/crop failures: {failed}")
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
