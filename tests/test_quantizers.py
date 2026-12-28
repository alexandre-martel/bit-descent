import torch
import math
from bitdescent.quantizers import (
    binarize_ste,
    paretoq_ste,
    quantize_1bit,
    quantize_paretoq,
    quantize_seq,
    seq_ste,
    QuantLinear,
    bit_schedule,
)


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


def test_paretoq_forward_2bit_matches_paper_levels():
    W = torch.tensor([[-1.0, -0.5, 0.0, 0.5, 1.0]])
    alpha = torch.ones((1, 1))
    expected = torch.tensor([[-0.75, -0.75, 0.25, 0.25, 0.75]])
    assert torch.allclose(quantize_paretoq(W, 2, alpha), expected)


def test_paretoq_forward_3bit_uses_integer_code_range():
    W = torch.tensor([[-4.0, -1.4, 0.2, 3.8, 5.0]])
    alpha = torch.ones((1, 1))
    expected = torch.tensor([[-4.0, -1.0, 0.0, 3.0, 3.0]])
    assert torch.allclose(quantize_paretoq(W, 3, alpha), expected)


def test_paretoq_ste_3bit_clips_weight_and_alpha_gradients():
    W = torch.tensor([[-4.5, -1.25, 0.25, 2.5, 3.5]], requires_grad=True)
    alpha = torch.ones((1, 1), requires_grad=True)
    paretoq_ste(W, alpha, 3).sum().backward()
    assert torch.equal(W.grad, torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0]]))
    assert torch.allclose(alpha.grad, torch.tensor([[-1.5]]))


def test_paretoq_ste_2bit_clips_weight_and_alpha_gradients():
    W = torch.tensor([[-1.2, -0.25, 0.3, 1.2]], requires_grad=True)
    alpha = torch.ones((1, 1), requires_grad=True)
    paretoq_ste(W, alpha, 2).sum().backward()
    assert torch.equal(W.grad, torch.tensor([[0.0, 1.0, 1.0, 0.0]]))
    assert torch.allclose(alpha.grad, torch.tensor([[-0.05]]))


def test_paretoq_ste_158bit_uses_k3():
    W = torch.tensor([[-0.75, -0.25, 0.25, 0.75]])
    alpha = torch.ones((1, 1))
    expected = torch.tensor([[-1.0, -1.0 / 3, 1.0 / 3, 1.0]])
    assert torch.allclose(paretoq_ste(W, alpha, 1.58), expected)
    assert torch.allclose(quantize_paretoq(W, 1.58, alpha), expected)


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
    for bits in (1, 2, 3, 4):
        layer = QuantLinear(16, 8, bits)
        layer.init_alpha()
        assert torch.allclose(
            layer.quantized_weight(),
            quantize_paretoq(layer.weight.data.float(), bits),
            atol=1e-6,
        )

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


def test_seq_ste_fractional_bits():
    """Table for 0.9 weight (alpha = 1)"""
    w, a = torch.tensor([[0.9]]), torch.tensor([[1.0]])
    for b, expected in [(3, 0.875), (2.5, 0.8232), (2, 0.75), (1.5, 0.6464), (1, 0.5)]:
        assert abs(seq_ste(w, a, b).item() - expected) < 1e-3, b

def test_bit_schedule():
    assert bit_schedule(0, 4.0, 1.0, 1000) == 4.0
    assert abs(bit_schedule(500, 4.0, 1.0, 1000) - (4 - 3 * math.sin(math.pi / 4))) < 1e-9   # ≈ 1.879
    assert bit_schedule(1000, 4.0, 1.0, 1000) == 1.0
    assert bit_schedule(5000, 4.0, 1.0, 1000) == 1.0
    values = [bit_schedule(t, 4.0, 1.0, 1000) for t in range(0, 1001, 50)]
    assert all(x >= y for x, y in zip(values, values[1:]))       # never goes back up

def test_relax_1bit_is_binary_half_alpha():
    layer = QuantLinear(64, 32, bits=4.0, relax=True)
    layer.init_alpha()
    layer.bits = 1.0
    Wq = layer.quantized_weight()
    for i in range(32):
        assert Wq[i].unique().numel() <= 2
        assert torch.allclose(Wq[i].abs(), layer.alpha[i] / 2)    # ±alpha/2, no jump to ±alpha

def test_relax_no_jump_near_integer_bits():
    #A small change of bits must give a tiny change of weights (the whole point of RelaxSEQ)
    layer = QuantLinear(256, 128, bits=2.01, relax=True)
    layer.init_alpha()
    w1 = layer.quantized_weight().detach()
    layer.bits = 2.0
    w2 = layer.quantized_weight().detach()
    assert (w1 - w2).abs().mean() < 0.01 * layer.alpha.mean()