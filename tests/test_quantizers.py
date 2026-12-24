import torch
from bitdescent.quantizers import quantize_1bit, quantize_seq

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