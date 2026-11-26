from torch.utils.data import DataLoader

from .dataset import DeepfakeDataset


def create_dataloader(
    manifest_path,
    batch_size=2,
    shuffle=True,
    num_workers=0,
    transform=None,
):
    """
    Create a PyTorch DataLoader for deepfake face classification.

    An optional transform can be supplied for training augmentation.
    Validation and test loaders should use the default transform.
    """

    dataset = DeepfakeDataset(
        manifest_path=manifest_path,
        image_size=256,
        transform=transform,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )
