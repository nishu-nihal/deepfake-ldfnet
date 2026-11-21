import torch
import torch.nn as nn

from .constrained_conv import ConstrainedConv2d
from .traceblock import TraceBlock


class GTR(nn.Module):
    """
    Global Texture Representation (GTR) branch of LDFnet.

    Structure:

        Input
          ↓
        Constrained Convolution
          ↓
        TraceBlock × 5
          ↓
        Global texture features

    The paper specifies the use of one constrained convolution
    followed by five TraceBlocks. The exact channel/stride
    configuration is kept configurable here so that we do not
    silently invent architecture values not explicitly available
    from the paper text.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 64,
        num_blocks: int = 5,
        strides=None,
    ):
        super().__init__()

        if in_channels <= 0:
            raise ValueError(
                "in_channels must be greater than 0."
            )

        if channels <= 0:
            raise ValueError(
                "channels must be greater than 0."
            )

        if num_blocks != 5:
            raise ValueError(
                "LDFnet GTR uses five TraceBlocks."
            )

        if strides is None:
            strides = [1, 1, 1, 1, 1]

        if len(strides) != num_blocks:
            raise ValueError(
                "The number of strides must match num_blocks."
            )

        self.in_channels = in_channels
        self.channels = channels
        self.num_blocks = num_blocks

        # ---------------------------------------------------------
        # Low-level manipulation trace extraction
        # ---------------------------------------------------------
        self.constrained_conv = ConstrainedConv2d(
            in_channels=in_channels,
            out_channels=channels,
            kernel_size=5,
            stride=1,
            padding=2,
        )

        # ---------------------------------------------------------
        # Hierarchical global texture representation
        # ---------------------------------------------------------
        self.traceblocks = nn.ModuleList(
            [
                TraceBlock(
                    channels=channels,
                    mlp_ratio=2.0,
                    stride=strides[i],
                )
                for i in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if x.dim() != 4:
            raise ValueError(
                "GTR expects input with shape [B, C, H, W]."
            )

        # ---------------------------------------------------------
        # 1. Extract low-level manipulation traces
        # ---------------------------------------------------------
        x = self.constrained_conv(x)

        # ---------------------------------------------------------
        # 2. Extract high-level global texture information
        # ---------------------------------------------------------
        for block in self.traceblocks:
            x = block(x)

        return x