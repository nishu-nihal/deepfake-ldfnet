import torch
import torch.nn as nn

from .basenet import BaseNet
from .gtr import GTR
from .dfm import DFM


class LDFNet(nn.Module):
    """
    LDFNet-based binary face forgery detector.

    Supports configurable DFM attention:
        - sigmoid
        - softmax

    GTR normalization is an experimental modification,
    not an exact reproduction of the original paper.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 64,
        num_classes: int = 2,
        use_norm: bool = False,
        attention_mode: str = "sigmoid",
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

        if attention_mode not in ("sigmoid", "softmax"):
            raise ValueError(
                "attention_mode must be 'sigmoid' or 'softmax'."
            )

        self.in_channels = in_channels
        self.channels = channels
        self.num_classes = num_classes
        self.use_norm = use_norm
        self.attention_mode = attention_mode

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

        # Experimental GTR feature normalization.
        self.gtr_norm = nn.BatchNorm2d(channels)

        # Dynamic feature fusion.
        self.dfm = DFM(
            channels=channels,
            attention_mode=attention_mode,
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

        local_feature = self.basenet(x)

        global_feature = self.gtr(x)
        global_feature = self.gtr_norm(global_feature)

        fused_feature = self.dfm(
            local_feature,
            global_feature,
        )

        fused_feature = fused_feature.flatten(start_dim=1)

        logits = self.classifier(fused_feature)

        return logits
