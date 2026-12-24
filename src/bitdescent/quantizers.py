import torch

def quantize_1bit(W):
    """ for every weight matrix W = (in x out), returns the 
    quantized matrix where every line i become alpha_i * sign(W[i])"""

    alpha = torch.mean(W.abs(), dim=-1, keepdim=True)
    s = torch.where(W >= 0, 1.0, -1.0)
    return alpha * s


def quantize_seq(W, bits):
    """SEQ Quantization, here the alpha by line is max(abs(W)) of the line
    the different level become then : alpha * (j + 0.5) /k for j between -k and k-1"""

    k = 2 ** (bits - 1)
    alpha = W.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) 

    x = W / alpha * k - 0.5

    q = torch.round(x).clamp(-k, k-1)

    return alpha * (q + 0.5) / k