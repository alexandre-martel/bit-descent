import torch
import math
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
    return alpha / k * (z_ste + 0.5)

class QuantLinear(torch.nn.Linear):

    def __init__(self, in_features, out_features, bits, bias=False, device=None, dtype=None, relax=False):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        
        self.bits = bits
        self.relax = relax  
        self.alpha = torch.nn.Parameter(torch.ones(out_features, 1, device=device, dtype=torch.float32))

    @torch.no_grad()
    def init_alpha(self):
        W = self.weight.float()
    
        a = W.abs().mean(dim=-1, keepdim=True) if self.bits == 1 else W.abs().amax(dim=-1, keepdim=True)
        self.alpha.copy_(a)

    def quantized_weight(self):
        W = self.weight.float()   
        if self.relax:
            Wq = seq_ste(W, self.alpha, self.bits)
        else:                            
            Wq = binarize_ste(W, self.alpha) if self.bits == 1 else seq_ste(W, self.alpha, self.bits)
        return Wq.to(self.weight.dtype)

    def forward(self, x):
        return F.linear(x, self.quantized_weight(), self.bias)

# Specific at RelaxQAT
def bit_schedule(step, b_start, b_end, descent_steps):
    if step >= descent_steps:
        return b_end
    return b_start - (b_start - b_end) * math.sin((math.pi/2) * (step/descent_steps))


