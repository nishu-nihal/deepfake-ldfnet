from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from inference.predict import DeepfakePredictor


class DeepfakeVideoPredictor:
    """Experimental video analysis using frame-level LDFNet predictions."""

    def __init__(self, predictor=None, max_frames=20):
        self.predictor = predictor or DeepfakePredictor()
        self.max_frames = max_frames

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

            results = []

            for frame_index in np.unique(frame_indices):
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                success, frame = capture.read()

                if not success:
                    continue

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)

                tensor = self.predictor.transform(pil_image).unsqueeze(0)
                tensor = tensor.to(self.predictor.device)

                import torch

                with torch.inference_mode():
                    logits = self.predictor.model(tensor)
                    probabilities = torch.softmax(logits, dim=1)[0]

                results.append({
                    "frame_number": int(frame_index),
                    "real_probability": float(probabilities[0].item()),
                    "fake_probability": float(probabilities[1].item()),
                })

            if not results:
                raise ValueError("Could not extract any readable video frames.")

            average_real = float(np.mean([
                item["real_probability"] for item in results
            ]))

            average_fake = float(np.mean([
                item["fake_probability"] for item in results
            ]))

            return {
                "video": video_path.name,
                "frames_analyzed": len(results),
                "predicted_class": "FAKE" if average_fake >= average_real else "REAL",
                "real_probability": average_real,
                "fake_probability": average_fake,
                "frame_results": results,
                "note": (
                    "Experimental frame-averaging approach. "
                    "Not validated for reliable real-world video detection."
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
