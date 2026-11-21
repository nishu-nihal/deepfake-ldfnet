
import torch
import torch.nn as nn

from .layers import DepthwiseSeparableConv
from .sge import SGE


class BaseNet(nn.Module):
    """
    BaseNet: Local visual artifact extraction branch of LDFNet.

    Each depthwise separable convolution is followed by SGE.
    Optional BatchNorm is available for experimentation and is
    disabled by default to preserve existing model behavior.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 64,
        num_layers: int = 5,
        use_norm: bool = False,
    ):
        super().__init__()

        if in_channels <= 0:
            raise ValueError("in_channels must be greater than 0.")

        if channels <= 0:
            raise ValueError("channels must be greater than 0.")

        if num_layers != 5:
            raise ValueError(
                "LDFNet BaseNet uses five depthwise separable convolution layers."
            )

        self.in_channels = in_channels
        self.channels = channels
        self.num_layers = num_layers
        self.use_norm = use_norm

        layers = []

        for layer_index in range(num_layers):
            current_in_channels = (
                in_channels if layer_index == 0 else channels
            )

            layers.append(
                DepthwiseSeparableConv(
                    in_channels=current_in_channels,
                    out_channels=channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    use_norm=use_norm,
                )
            )

            layers.append(
                SGE(
                    channels=channels,
                    groups=8,
                )
            )

        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(
                "BaseNet expects input with shape [B, C, H, W]."
            )

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, "
                f"but received {x.shape[1]}."
            )

        return self.layers(x)
