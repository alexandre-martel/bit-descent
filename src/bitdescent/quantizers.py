import torch
import torch.nn.functional as F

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

# Function including Backward

def binarize_ste(W, alpha):
    """
    Forwrd : alpha * sign(W)
    Backward grad vs W : grad * 1[abs(W) <= alpha]
    Backward grad vs alpha : sum grad * sign(W)
    """
    s = torch.where(W >= 0, 1.0, -1.0).to(W.dtype)   # une comparaison n'a pas de gradient : s est constant
    mask = (W.abs() <= alpha).to(W.dtype)

    return alpha * s + (W - W.detach())* mask

def seq_ste(W, alpha, bits):
    """
    Forward : same than quantize_seq(W, bits, alpha)
    Backward : round is replaced by identity in (abs(W) <= alpha)
    """

    k = 2 ** (bits - 1)
    alpha = alpha.clamp(min=1e-5)
    z = W / alpha * k - 0.5                                   
    q = torch.clamp(torch.round(z), -k, k - 1).detach()       
    mask = ((z >= -k - 0.5) & (z <= k - 0.5)).to(W.dtype)    

    z_ste = q + (z - z.detach()) * mask

    return alpha * (q + 0.5) / k