import torch
from model.sge import SGE


def test_output_shape():
    model = SGE(channels=64, groups=8)
    x = torch.randn(2, 64, 32, 32)
    y = model(x)
    assert y.shape == x.shape


def test_output_is_finite():
    model = SGE(channels=64, groups=8)
    x = torch.randn(2, 64, 32, 32)
    y = model(x)
    assert torch.isfinite(y).all()


def test_gradient_flow():
    model = SGE(channels=64, groups=8)
    x = torch.randn(2, 64, 16, 16, requires_grad=True)
    model(x).mean().backward()
    assert x.grad is not None
    assert model.weight.grad is not None
    assert model.bias.grad is not None


def test_invalid_group_configuration():
    try:
        SGE(channels=63, groups=8)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for invalid group configuration")
