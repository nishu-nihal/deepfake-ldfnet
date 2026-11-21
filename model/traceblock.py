
import torch
import torch.nn as nn

from .layers import DepthwiseSeparableConv


class TraceBlock(nn.Module):
    """
    Experimental LDFNet-inspired TraceBlock.

    Local branch:
        Depthwise separable convolution.

    Global branch:
        Depthwise spatial convolution, pointwise convolution,
        and channel-wise global-context modulation.

    Fusion:
        Dynamic weighted combination of local and global features,
        followed by a residual connection.

    Note:
        This is an experimental modification, not an exact
        reproduction of the published LDFNet architecture.
    """

    def __init__(
        self,
        channels: int,
        mlp_ratio: float = 2.0,
        stride: int = 1,
    ):
        super().__init__()

        if channels <= 0:
            raise ValueError("channels must be greater than 0.")

        if mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be greater than 0.")

        if stride not in (1, 2):
            raise ValueError("stride must be either 1 or 2.")

        hidden_channels = max(1, int(channels * mlp_ratio))

        self.channels = channels
        self.stride = stride

        self.local_branch = DepthwiseSeparableConv(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=stride,
            padding=1,
        )

        self.global_spatial = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.GELU(),
        )

        self.global_mlp = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, channels),
            nn.Sigmoid(),
        )

        self.raw_w1 = nn.Parameter(torch.tensor(0.0))
        self.raw_w2 = nn.Parameter(torch.tensor(0.0))

        # Residual shortcut:
        # Match the output dimensions when stride changes.
        if stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(
                "TraceBlock expects input with shape [B, C, H, W]."
            )

        if x.shape[1] != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels, "
                f"but received {x.shape[1]}."
            )

        # Preserve an input path for residual learning.
        residual = self.shortcut(x)

        # Local features.
        local_feature = self.local_branch(x)

        # Spatially varying global-branch features.
        global_feature = self.global_spatial(x)

        # Channel-wise global-context modulation.
        global_context = global_feature.mean(dim=(2, 3))
        channel_gate = self.global_mlp(global_context)
        channel_gate = channel_gate.unsqueeze(-1).unsqueeze(-1)

        global_feature = global_feature * channel_gate

        if local_feature.shape != global_feature.shape:
            raise RuntimeError(
                "Local and global branch shapes do not match: "
                f"{local_feature.shape} vs {global_feature.shape}"
            )

        if local_feature.shape != residual.shape:
            raise RuntimeError(
                "Residual and branch shapes do not match: "
                f"{residual.shape} vs {local_feature.shape}"
            )

        w1 = torch.sigmoid(self.raw_w1)
        w2 = torch.sigmoid(self.raw_w2)

        branch_output = (
            w1 * local_feature
            + w2 * global_feature
        )

        # Residual connection helps preserve feature information.
        output = residual + branch_output

        return output

    def get_fusion_weights(self):
        return (
            torch.sigmoid(self.raw_w1),
            torch.sigmoid(self.raw_w2),
        )
