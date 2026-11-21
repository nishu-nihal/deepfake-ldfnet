
import torch
import torch.nn as nn

from .basenet import BaseNet
from .gtr import GTR
from .dfm import DFM


class LDFNet(nn.Module):
    """
    LDFNet-based binary face forgery detector.

    Pipeline:
        Input image
            ↓
        BaseNet (local artifact features)
        GTR (global texture features)
            ↓
        GTR feature normalization
            ↓
        DFM (dynamic feature fusion)
            ↓
        Binary classifier
            ↓
        Real / Fake logits

    Note:
        GTR normalization is an experimental modification
        to investigate feature-scale imbalance. This is not
        an exact reproduction of the original LDFNet paper.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 64,
        num_classes: int = 2,
        use_norm: bool = False,
    ):
        super().__init__()

        if in_channels <= 0:
            raise ValueError("in_channels must be greater than 0.")

        if channels <= 0:
            raise ValueError("channels must be greater than 0.")

        if num_classes != 2:
            raise ValueError(
                "LDFNet requires exactly 2 classes: real and fake."
            )

        self.in_channels = in_channels
        self.channels = channels
        self.num_classes = num_classes
        self.use_norm = use_norm

        # Local artifact branch.
        self.basenet = BaseNet(
            in_channels=in_channels,
            channels=channels,
            use_norm=use_norm,
        )

        # Global texture branch.
        self.gtr = GTR(
            in_channels=in_channels,
            channels=channels,
        )

        # Experimental normalization for GTR features.
        self.gtr_norm = nn.BatchNorm2d(channels)

        # Dynamic feature fusion.
        self.dfm = DFM(
            channels=channels,
        )

        # Binary classifier: 0 = Real, 1 = Fake.
        self.classifier = nn.Linear(
            in_features=channels,
            out_features=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(
                "LDFNet expects input with shape [B, C, H, W]."
            )

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, "
                f"but received {x.shape[1]}."
            )

        # Extract local artifact features.
        local_feature = self.basenet(x)

        # Extract and normalize global texture features.
        global_feature = self.gtr(x)
        global_feature = self.gtr_norm(global_feature)

        # Fuse local and global features.
        fused_feature = self.dfm(
            local_feature,
            global_feature,
        )

        # [B, C, 1, 1] -> [B, C]
        fused_feature = fused_feature.flatten(start_dim=1)

        # [B, C] -> [B, num_classes]
        logits = self.classifier(fused_feature)

        return logits
