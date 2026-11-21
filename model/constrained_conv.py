import torch
import torch.nn as nn
import torch.nn.functional as F


class ConstrainedConv2d(nn.Module):
    """
    Constrained convolution used as the low-level trace extraction
    layer at the beginning of LDFnet's GTR branch.

    The convolution kernel is constrained so that the sum of all
    coefficients in each kernel is approximately zero.

    Input:
        [B, in_channels, H, W]

    Output:
        [B, out_channels, H_out, W_out]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        padding: int = 2,
    ):
        super().__init__()

        if in_channels <= 0:
            raise ValueError(
                "in_channels must be greater than 0."
            )

        if out_channels <= 0:
            raise ValueError(
                "out_channels must be greater than 0."
            )

        if kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size must be odd."
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # Unconstrained learnable parameters.
        self.weight = nn.Parameter(
            torch.empty(
                out_channels,
                in_channels,
                kernel_size,
                kernel_size,
            )
        )

        # Initialize the unconstrained parameters.
        nn.init.kaiming_normal_(
            self.weight,
            mode="fan_out",
            nonlinearity="relu",
        )

    def _constrained_weight(self):
        """
        Construct the constrained kernel.

        The center coefficient is set to the negative sum
        of all surrounding coefficients.

        Therefore:

            sum(kernel coefficients) ≈ 0
        """

        weight = self.weight.clone()

        center = self.kernel_size // 2

        # Ignore the center coefficient when calculating
        # the surrounding coefficient sum.
        surrounding = weight.clone()

        surrounding[:, :, center, center] = 0.0

        surrounding_sum = surrounding.sum(
            dim=(2, 3),
            keepdim=True,
        )

        # Force the center coefficient to make the complete
        # kernel approximately zero-sum.
        weight[:, :, center, center] = (
            -surrounding_sum[:, :, 0, 0]
        )

        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if x.dim() != 4:
            raise ValueError(
                "ConstrainedConv2d expects input with shape "
                "[B, C, H, W]."
            )

        constrained_weight = self._constrained_weight()

        return F.conv2d(
            x,
            constrained_weight,
            bias=None,
            stride=self.stride,
            padding=self.padding,
        )