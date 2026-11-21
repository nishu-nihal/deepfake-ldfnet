import torch

from torch.utils.data import DataLoader

from .dataset import DeepfakeDataset


def create_dataloader(
    manifest_path,
    batch_size=2,
    shuffle=True,
    num_workers=0,
):
    """
    Create a PyTorch DataLoader for the deepfake dataset.

    Args:
        manifest_path: Path to CSV manifest.
        batch_size: Number of samples per batch.
        shuffle: Whether to shuffle samples.
        num_workers: Number of DataLoader worker processes.

    Returns:
        PyTorch DataLoader.
    """

    dataset = DeepfakeDataset(
        manifest_path=manifest_path,
        image_size=256,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )

    return dataloader