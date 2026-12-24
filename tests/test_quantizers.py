import torch
from bitdescent.quantizers import binarize_ste, seq_ste, QuantLinear, quantize_1bit, quantize_seq


W = torch.tensor([[0.9, -0.3, 0.1],
                  [-0.6, 0.45, 0.2]])

def test_1bit_values():
    expected = torch.tensor([[0.4333, -0.4333, 0.4333],
                             [-0.4167, 0.4167, 0.4167]])
    assert torch.allclose(quantize_1bit(W), expected, atol=1e-4)

def test_1bit_two_values_per_row():
    Wr = torch.randn(64, 128)
    Q = quantize_1bit(Wr)
    for row in Q:
        assert row.unique().numel() <= 2

def test_1bit_zero_is_positive():
    Q = quantize_1bit(torch.tensor([[0.0, 1.0, -1.0]]))
    assert Q[0, 0] > 0


def test_2bit_values():
    expected = torch.tensor([[0.675, -0.225, 0.225],
                             [-0.45, 0.45, 0.15]])
    assert torch.allclose(quantize_seq(W, 2), expected, atol=1e-4)

def test_2bit_four_values_per_row():
    Q = quantize_seq(torch.randn(64, 128), 2)
    for row in Q:
        assert row.unique().numel() <= 4

# !! AI Generated tests !!
def test_binarize_ste_values_and_gradients():
    W = torch.tensor([[0.9, -0.3, 0.1]], requires_grad=True)
    alpha = torch.tensor([[0.5]], requires_grad=True)
    wq = binarize_ste(W, alpha)
    assert torch.allclose(wq, torch.tensor([[0.5, -0.5, 0.5]]))
    wq.sum().backward()                                    # gradient venant d'en haut = 1 partout
    assert torch.allclose(W.grad, torch.tensor([[0., 1., 1.]]))   # 0,9 > alpha : pas de gradient
    assert torch.allclose(alpha.grad, torch.tensor([[1.0]]))      # +1 -1 +1


def test_seq_ste_values_and_gradients():
    W = torch.tensor([[0.9, -0.35, 0.1]], requires_grad=True)
    alpha = torch.tensor([[0.6]], requires_grad=True)
    wq = seq_ste(W, alpha, 2)
    assert torch.allclose(wq, torch.tensor([[0.45, -0.45, 0.15]]), atol=1e-5)
    wq.sum().backward()
    assert torch.allclose(W.grad, torch.tensor([[0., 1., 1.]]))
    assert torch.allclose(alpha.grad, torch.tensor([[0.6667]]), atol=1e-4)   # 0,75 - 0,1667 + 0,0833

def test_quantlinear_matches_direct():
    for bits, direct in [(1, quantize_1bit), (2, lambda W: quantize_seq(W, 2))]:
        layer = QuantLinear(16, 8, bits)
        layer.init_alpha()
        assert torch.allclose(layer.quantized_weight(), direct(layer.weight.data), atol=1e-6)

def test_quantlinear_1bit_two_values_per_row():
    layer = QuantLinear(128, 64, 1)
    layer.init_alpha()
    for row in layer.quantized_weight():
        assert row.unique().numel() <= 2

def test_quantlinear_gradients_flow():
    layer = QuantLinear(16, 8, 1)
    layer.init_alpha()
    layer(torch.randn(4, 16)).sum().backward()
    assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
    assert layer.alpha.grad is not None and layer.alpha.grad.abs().sum() > 0