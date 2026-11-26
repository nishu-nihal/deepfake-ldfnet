from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from inference.predict import DeepfakePredictor


class DeepfakeVideoPredictor:
    """Video prediction using YuNet face crops and LDFNet frame scores."""

    def __init__(
        self,
        predictor=None,
        max_frames=20,
        face_detector_path="face_detection_yunet_2023mar.onnx",
        face_threshold=0.8,
    ):
        self.predictor = predictor or DeepfakePredictor()
        self.max_frames = max_frames
        self.face_detector_path = Path(face_detector_path)
        self.face_threshold = face_threshold

        if not self.face_detector_path.is_file():
            raise FileNotFoundError(
                f"YuNet face detector not found: {self.face_detector_path}"
            )

    def _create_detector(self, width, height):
        return cv2.FaceDetectorYN.create(
            str(self.face_detector_path),
            "",
            (width, height),
            self.face_threshold,
            0.3,
            5000,
        )

    def _predict_image(self, image):
        tensor = self.predictor.transform(image).unsqueeze(0)
        tensor = tensor.to(self.predictor.device)

        with torch.inference_mode():
            logits = self.predictor.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        return (
            float(probabilities[0].item()),
            float(probabilities[1].item()),
        )

    def predict(self, video_path):
        video_path = Path(video_path)

        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise ValueError("Unable to open the video file.")

        try:
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

            if total_frames <= 0:
                raise ValueError("Video contains no readable frames.")

            frame_indices = np.linspace(
                0,
                total_frames - 1,
                min(self.max_frames, total_frames),
                dtype=int,
            )

            detector = None
            results = []

            for frame_index in np.unique(frame_indices):
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                success, frame = capture.read()

                if not success:
                    continue

                height, width = frame.shape[:2]

                if detector is None:
                    detector = self._create_detector(width, height)

                _, faces = detector.detect(frame)

                face_detected = faces is not None and len(faces) > 0
                face_confidence = None

                if face_detected:
                    face = faces[np.argmax(faces[:, 14])]
                    x, y, w, h = map(int, face[:4])

                    x1 = max(0, x)
                    y1 = max(0, y)
                    x2 = min(width, x + w)
                    y2 = min(height, y + h)

                    crop = frame[y1:y2, x1:x2]

                    if crop.size > 0:
                        image_array = cv2.cvtColor(
                            crop, cv2.COLOR_BGR2RGB
                        )
                        face_confidence = float(face[14])
                        prediction_source = "face_crop"
                    else:
                        face_detected = False

                if not face_detected:
                    image_array = cv2.cvtColor(
                        frame, cv2.COLOR_BGR2RGB
                    )
                    prediction_source = "full_frame"

                image = Image.fromarray(image_array)
                real_probability, fake_probability = self._predict_image(
                    image
                )

                results.append({
                    "frame_number": int(frame_index),
                    "real_probability": real_probability,
                    "fake_probability": fake_probability,
                    "prediction_source": prediction_source,
                    "face_confidence": face_confidence,
                })

            if not results:
                raise ValueError(
                    "Could not extract any readable video frames."
                )

            average_real = float(np.mean([
                item["real_probability"] for item in results
            ]))
            average_fake = float(np.mean([
                item["fake_probability"] for item in results
            ]))

            face_frames = sum(
                item["prediction_source"] == "face_crop"
                for item in results
            )

            return {
                "video": video_path.name,
                "frames_analyzed": len(results),
                "face_frames": face_frames,
                "fallback_frames": len(results) - face_frames,
                "predicted_class": (
                    "FAKE" if average_fake >= average_real else "REAL"
                ),
                "real_probability": average_real,
                "fake_probability": average_fake,
                "frame_results": results,
                "note": (
                    "Experimental YuNet face-crop inference with "
                    "full-frame fallback when no usable face is detected. "
                    "Video-level reliability requires further validation."
                ),
            }

        finally:
            capture.release()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python -m inference.video_predict path/to/video.mp4"
        )

    video_predictor = DeepfakeVideoPredictor()
    print(video_predictor.predict(sys.argv[1]))
