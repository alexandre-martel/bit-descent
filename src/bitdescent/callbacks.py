from bitdescent.quantizers import QuantLinear, bit_schedule
from transformers import TrainerCallback

class BitScheduleCallback(TrainerCallback):

    """
    Before each optimizer step, set the bit-width of every QuantLinear from the schedule
    """

    def __init__(self, model, b_start, b_end, descent_steps):

        self.model, self.b_start, self.b_end, self.descent_steps = model, b_start, b_end, descent_steps
        self.bits = b_start

    def on_step_begin(self, args, state, control, **kwargs):
        self.bits = bit_schedule(state.global_step, self.b_start, self.b_end, self.descent_steps)
        for m in self.model.modules():
            if isinstance(m, QuantLinear):
                m.bits = self.bits

    def on_log(self, args, state, control, logs=None, **k):
        if logs and "loss" in logs:
            print(f"    bits = {self.bits:.3f}")

