"""Exponential Moving Average for model parameters."""

import torch


class EMA:
    """Maintains an exponential moving average of model parameters.

    Usage:
        ema = EMA(model, decay=0.999)
        # After each optimizer step:
        ema.update()
        # For evaluation (swap in EMA weights):
        ema.apply_shadow()
        evaluate(model)
        ema.restore()
    """

    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self):
        """Update shadow params: shadow = decay * shadow + (1-decay) * param."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].lerp_(param.data, 1 - self.decay)

    def apply_shadow(self):
        """Replace model params with EMA (shadow) params. Call restore() after."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self):
        """Restore original model params after apply_shadow()."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict):
        for k, v in state_dict.items():
            if k in self.shadow:
                self.shadow[k] = v.clone()
