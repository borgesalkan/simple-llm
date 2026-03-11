"""Custom optimizers: Lion and CPU-offloaded optimizer wrapper."""

import torch
from torch.optim import Optimizer


class Lion(Optimizer):
    """Lion optimizer (Chen et al., 2023) — EvoLved Sign Momentum.

    Benefits over AdamW:
    - 2x less memory (one momentum buffer vs two)
    - Uses sign of momentum for updates (simpler computation)
    """

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                beta1, beta2 = group["betas"]

                # Decoupled weight decay
                if group["weight_decay"] != 0:
                    p.mul_(1 - group["lr"] * group["weight_decay"])

                # Update: sign of interpolation between momentum and gradient
                update = exp_avg.lerp(grad, 1 - beta1)
                p.add_(update.sign_(), alpha=-group["lr"])

                # Update momentum (different beta for the EMA)
                exp_avg.lerp_(grad, 1 - beta2)

        return loss


class CPUOffloadOptimizer:
    """Wraps an optimizer to keep states on CPU, saving GPU memory.

    Each step: copy params+grads to CPU -> optimizer step -> copy params back.
    Trades ~2x data transfer per step for ~2x GPU memory savings (no optimizer states on GPU).
    """

    def __init__(self, gpu_param_groups, optimizer_class, **opt_kwargs):
        self.gpu_params = []
        self.cpu_params = []

        cpu_param_groups = []
        for group in gpu_param_groups:
            gpu_ps = list(group["params"])
            cpu_ps = [p.detach().clone().cpu().requires_grad_(True) for p in gpu_ps]
            self.gpu_params.extend(gpu_ps)
            self.cpu_params.extend(cpu_ps)
            cpu_group = {k: v for k, v in group.items() if k != "params"}
            cpu_group["params"] = cpu_ps
            cpu_param_groups.append(cpu_group)

        self.optimizer = optimizer_class(cpu_param_groups, **opt_kwargs)

    @torch.no_grad()
    def step(self):
        for gpu_p, cpu_p in zip(self.gpu_params, self.cpu_params):
            if gpu_p.grad is not None:
                cpu_p.data.copy_(gpu_p.data.cpu())
                cpu_p.grad = gpu_p.grad.cpu()

        self.optimizer.step()

        for gpu_p, cpu_p in zip(self.gpu_params, self.cpu_params):
            gpu_p.data.copy_(cpu_p.data.to(gpu_p.device))

    def zero_grad(self, set_to_none=True):
        for p in self.gpu_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)
