from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from inference.predict import DeepfakePredictor


VIDEO = Path(
    "datasets/ffpp/raw/manipulated_sequences/"
    "Deepfakes/c23/videos/720_672.mp4"
)
YUNET = Path("face_detection_yunet_2023mar.onnx")
MAX_FRAMES = 20


def main():
    predictor = DeepfakePredictor()

    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(
        0, total_frames - 1, min(MAX_FRAMES, total_frames), dtype=int
    )

    detector = None
    results = []

    try:
        for index in np.unique(indices):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            success, frame = capture.read()

            if not success:
                continue

            height, width = frame.shape[:2]

            if detector is None:
                detector = cv2.FaceDetectorYN.create(
                    str(YUNET), "", (width, height), 0.8, 0.3, 5000
                )

            _, faces = detector.detect(frame)

            if faces is None or len(faces) == 0:
                print(f"Frame {index}: NO FACE DETECTED")
                continue

            # Use the highest-confidence detected face.
            face = faces[np.argmax(faces[:, 14])]
            x, y, w, h = map(int, face[:4])

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width, x + w)
            y2 = min(height, y + h)

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                print(f"Frame {index}: INVALID FACE CROP")
                continue

            image = Image.fromarray(
                cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            )
            tensor = predictor.transform(image).unsqueeze(0)
            tensor = tensor.to(predictor.device)

            with torch.inference_mode():
                probabilities = torch.softmax(
                    predictor.model(tensor), dim=1
                )[0]

            real = float(probabilities[0].item())
            fake = float(probabilities[1].item())

            results.append((real, fake))

            print(
                f"Frame {index:4d} | "
                f"face confidence {face[14]:.3f} | "
                f"REAL {real * 100:6.2f}% | "
                f"FAKE {fake * 100:6.2f}%"
            )

    finally:
        capture.release()

    if not results:
        print("No usable face crops were found.")
        return

    average_real = float(np.mean([r[0] for r in results]))
    average_fake = float(np.mean([r[1] for r in results]))

    print("\n===== FACE-CROP VIDEO SUMMARY =====")
    print(f"Frames with detected faces: {len(results)}")
    print(f"Average REAL: {average_real * 100:.2f}%")
    print(f"Average FAKE: {average_fake * 100:.2f}%")
    print(
        "Prediction:",
        "FAKE" if average_fake >= average_real else "REAL"
    )


if __name__ == "__main__":
    main()
