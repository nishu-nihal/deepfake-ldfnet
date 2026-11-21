from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class DeepfakeDataset(Dataset):
    """
    Dataset for binary deepfake face classification.

    Expected manifest format:

        image_path,label
        /path/to/real/image.jpg,0
        /path/to/fake/image.jpg,1

    Labels:
        0 = Real
        1 = Fake
    """

    def __init__(
        self,
        manifest_path,
        image_size=256,
        transform=None,
    ):
        self.manifest_path = Path(manifest_path)

        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest file not found: {self.manifest_path}"
            )

        self.image_size = image_size

        self.samples = self._load_manifest()

        if len(self.samples) == 0:
            raise ValueError(
                f"No samples found in manifest: {self.manifest_path}"
            )

        if transform is None:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(
                        (image_size, image_size)
                    ),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.transform = transform

    def _load_manifest(self):
        samples = []

        with self.manifest_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            for line_number, line in enumerate(
                file,
                start=1,
            ):
                line = line.strip()

                if not line:
                    continue

                # Allow a CSV-style header.
                if line_number == 1:
                    lower_line = line.lower()

                    if (
                        lower_line == "image_path,label"
                        or lower_line == "path,label"
                    ):
                        continue

                parts = line.split(",")

                if len(parts) != 2:
                    raise ValueError(
                        f"Invalid manifest line {line_number}: "
                        f"{line}"
                    )

                image_path = parts[0].strip()
                label_text = parts[1].strip()

                try:
                    label = int(label_text)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid label on line "
                        f"{line_number}: {label_text}"
                    ) from exc

                if label not in (0, 1):
                    raise ValueError(
                        f"Label must be 0 or 1 on line "
                        f"{line_number}, got {label}"
                    )

                samples.append(
                    (
                        image_path,
                        label,
                    )
                )

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        label = torch.tensor(
            label,
            dtype=torch.long,
        )

        return image, label