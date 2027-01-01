from bitdescent.quantizers import QuantLinear, bit_schedule
from transformers import TrainerCallback
import torch

class BitScheduleCallback(TrainerCallback):

    """
    Before each optimizer step, set the bit-width of every QuantLinear from the schedule
    """

    def __init__(self, model, b_start, b_end, descent_steps, alpha_reset=False):

        self.model, self.b_start, self.b_end, self.descent_steps = model, b_start, b_end, descent_steps
        self.alpha_reset, self.reset_done = alpha_reset, False
        self.bits = b_start

    def on_step_begin(self, args, state, control, **kwargs):
        self.bits = bit_schedule(state.global_step, self.b_start, self.b_end, self.descent_steps)
        for m in self.model.modules():
            if isinstance(m, QuantLinear):
                m.bits = self.bits
        if self.alpha_reset and not self.reset_done and state.global_step >= self.descent_steps:
            with torch.no_grad():
                for m in self.model.modules():
                    if isinstance(m, QuantLinear):
                        m.alpha.copy_(2 * m.weight.float().abs().mean(dim=-1, keepdim=True))
            self.reset_done = True
            print(f"    alpha reset at step {state.global_step}")

    def on_log(self, args, state, control, logs=None, **k):
        if logs and "loss" in logs:
            print(f"    bits = {self.bits:.3f}")
            

