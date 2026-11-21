from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from inference.predict import DeepfakePredictor


class GradCAM:
    """
    Grad-CAM visualization for the final pointwise convolution
    in the LDFNet local feature extraction branch.
    """

    def __init__(self, predictor=None):
        self.predictor = predictor or DeepfakePredictor()
        self.model = self.predictor.model
        self.device = self.predictor.device

        self.activations = None
        self.gradients = None

        self.target_layer = self.model.basenet.layers[8].pointwise

        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, image_path, output_path):
        image_path = Path(image_path)
        output_path = Path(output_path)

        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        original = Image.open(image_path).convert("RGB")
        input_tensor = self.predictor.transform(original)
        input_tensor = input_tensor.unsqueeze(0).to(self.device)

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        predicted_class = int(logits.argmax(dim=1).item())

        score = logits[0, predicted_class]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM could not capture model features.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0].detach().cpu().numpy()

        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        heatmap = np.uint8(255 * cam)
        heatmap_image = Image.fromarray(heatmap).resize(
            original.size,
            Image.Resampling.BILINEAR,
        )

        heatmap_rgb = np.asarray(heatmap_image.convert("RGB"))
        original_rgb = np.asarray(original)

        colored_heatmap = np.zeros_like(heatmap_rgb)
        colored_heatmap[:, :, 0] = heatmap_rgb[:, :, 0]
        colored_heatmap[:, :, 1] = np.clip(
            heatmap_rgb[:, :, 0] * 0.35, 0, 255
        ).astype(np.uint8)

        overlay = (
            0.55 * original_rgb + 0.45 * colored_heatmap
        ).clip(0, 255).astype(np.uint8)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay).save(output_path)

        return {
            "predicted_class": "FAKE" if predicted_class == 1 else "REAL",
            "heatmap_path": str(output_path),
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate LDFNet Grad-CAM.")
    parser.add_argument("image", help="Path to an input image")
    parser.add_argument(
        "--output",
        default="outputs/gradcam_result.jpg",
        help="Path for the Grad-CAM overlay",
    )

    args = parser.parse_args()

    gradcam = GradCAM()
    result = gradcam.generate(args.image, args.output)

    print("Prediction:", result["predicted_class"])
    print("Grad-CAM saved:", result["heatmap_path"])
