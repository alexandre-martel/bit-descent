import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

