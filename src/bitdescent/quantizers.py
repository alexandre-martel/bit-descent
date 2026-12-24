import torch

def quantize_1bit(W):
    """ for every weight matrix W = (in x out), returns the 
    quantized matrix where every line i become alpha_i * sign(W[i])"""

    alpha = torch.mean(W.abs(), dim=-1, keepdim=True)
    s = torch.where(W >= 0, 1.0, -1.0)
    return alpha * s


def quantize_seq(W, bits):
    pass