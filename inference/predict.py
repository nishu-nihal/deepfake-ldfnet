from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model.ldfnet import LDFNet
from model.multiscale_ldfnet import MultiScaleLDFNet


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "ldfnet_softmax_controlled_softmax_sge_no_bn.pth"
)


class DeepfakePredictor:
    """Reusable LDFNet image prediction engine."""

    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT, device=None):
        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )

        if device is None:
            device = (
                "mps" if torch.backends.mps.is_available() else "cpu"
            )

        self.device = torch.device(device)

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        attention_mode = checkpoint.get("attention_mode", "softmax")
        use_norm = checkpoint.get("use_norm", False)
        architecture = checkpoint.get("architecture", "ldfnet")
        use_normalization = checkpoint.get("normalize", False)

        if architecture == "multiscale":
            self.model = MultiScaleLDFNet(
                use_norm=use_norm,
                attention_mode=attention_mode,
            )
        elif architecture == "ldfnet":
            self.model = LDFNet(
                use_norm=use_norm,
                attention_mode=attention_mode,
            )
        else:
            raise ValueError(
                f"Unsupported checkpoint architecture: {architecture}"
            )

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        self.model.to(self.device)
        self.model.eval()

        transform_operations = [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ]

        if use_normalization:
            transform_operations.append(
                transforms.Normalize(
                    mean=(0.5, 0.5, 0.5),
                    std=(0.5, 0.5, 0.5),
                )
            )

        self.transform = transforms.Compose(transform_operations)

        print(f"Loaded checkpoint: {self.checkpoint_path.name}")
        print(f"Attention mode: {attention_mode}")
        print(f"Architecture: {architecture}")
        print(f"Input normalization: {use_normalization}")
        print(f"Device: {self.device}")

    def predict(self, image_path):
        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        predicted_index = int(probabilities.argmax().item())

        return {
            "image": str(image_path),
            "predicted_class": (
                "FAKE" if predicted_index == 1 else "REAL"
            ),
            "real_probability": float(probabilities[0].item()),
            "fake_probability": float(probabilities[1].item()),
        }


if __name__ == "__main__":
    predictor = DeepfakePredictor()

    image = (
        PROJECT_ROOT
        / "datasets/ffpp/faces_cropped/real/672/frame_000300.jpg"
    )

    print(predictor.predict(image))
