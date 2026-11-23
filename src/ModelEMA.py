'''

5. Exponential Moving Average (EMA) Weight Averaging (Step 2-B)

Eliminates the +0.0140 single-checkpoint optimism bias by evaluating k-NN on smoothed weights.

'''

from copy import deepcopy

class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema_model = deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad = False
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, model_p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)
        for ema_b, model_b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.data.copy_(model_b.data)

# Usage inside training loop (start updating around Epoch 8):
# ema = ModelEMA(encoder, decay=0.995)
# ... after optimizer.step() ...
# if epoch >= 8:
#     ema.update(encoder)
# Evaluate k-NN Macro-F1 using `ema.ema_model` instead of `encoder`!
