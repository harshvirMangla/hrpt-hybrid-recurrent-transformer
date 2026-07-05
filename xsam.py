import math
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer


_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def enable_running_stats(model: nn.Module):
    def _restore(m):
        if isinstance(m, _BN_TYPES) and hasattr(m, '_xsam_mom'):
            m.momentum = m._xsam_mom
    model.apply(_restore)


def disable_running_stats(model: nn.Module):
    def _freeze(m):
        if isinstance(m, _BN_TYPES):
            m._xsam_mom = m.momentum
            m.momentum = 0
    model.apply(_freeze)


class XSAM(Optimizer):
    def __init__(
        self,
        base_optimizer: Optimizer,
        rho: float = 0.15,
        rho_max: float = 0.30,
        steps: int = 1,
        alpha: float = 1.0,
        alpha_max: float = 2.0,
        alpha_delta: float = 0.1,
        is_dynamic: bool = True,
        eps: float = 1e-12,
    ):
        if rho <= 0:
            raise ValueError(f"rho must be > 0, got {rho}")
        if rho_max < rho:
            raise ValueError(f"rho_max ({rho_max}) must be >= rho ({rho})")

        self.base_optimizer = base_optimizer
        self.rho = rho
        self.rho_max = rho_max
        self.steps = steps
        self.alpha = alpha
        self.alpha_max = alpha_max
        self.alpha_delta = alpha_delta
        self.is_dynamic = is_dynamic
        self.eps = eps

        self._backup: list = []
        self._g0: list    = []

        defaults = dict(rho=rho, rho_max=rho_max)
        super().__init__(base_optimizer.param_groups, defaults)
        self.param_groups = self.base_optimizer.param_groups


    def _all_params(self):
        for group in self.param_groups:
            for p in group["params"]:
                yield p

    def _vec_norm(self, tensors) -> float:
        return math.sqrt(sum(t.norm().item() ** 2 for t in tensors)) + self.eps


    @torch.no_grad()
    def backup_param(self):
        self._backup = [p.data.clone() for p in self._all_params()]

    @torch.no_grad()
    def first_step(self, step: int = 0):
        grads = [p.grad for p in self._all_params()]

        if step == 0:
            self._g0 = [g.clone() if g is not None else None for g in grads]

        valid_grads = [g for g in grads if g is not None]
        g_norm = self._vec_norm(valid_grads)
        for p, g in zip(self._all_params(), grads):
            if g is None:
                continue
            p.data.add_(g * (self.rho / g_norm))

    @torch.no_grad()
    def second_step(
        self,
        update_alpha: bool = False,
        model=None,
        inputs=None,
        targets=None,
        criterion=None,
    ):
        params_k = [p.data.clone() for p in self._all_params()]
        grad_k   = [p.grad.clone() if p.grad is not None else None
                    for p in self._all_params()]

        displacements = [pk - b for pk, b in zip(params_k, self._backup)]
        disp_norm = self._vec_norm(displacements)
        v0 = [d / disp_norm for d in displacements]

        valid_gk = [g for g in grad_k if g is not None]
        gk_norm  = self._vec_norm(valid_gk)
        v1 = [
            g / gk_norm if g is not None else torch.zeros_like(b)
            for g, b in zip(grad_k, self._backup)
        ]

        if self.is_dynamic and update_alpha and model is not None:
            best_alpha = self._find_best_alpha(model, inputs, targets, criterion, v0, v1)
        else:
            best_alpha = self.alpha

        direction = self._slerp(v0, v1, best_alpha)
        for p, d, gk in zip(self._all_params(), direction, grad_k):
            if gk is not None:
                p.grad = d * gk_norm

        for p, b in zip(self._all_params(), self._backup):
            p.data.copy_(b)

        self.base_optimizer.step()


    def _slerp(self, v0, v1, alpha: float):
        dot = sum((a * b).sum().item() for a, b in zip(v0, v1))
        dot = max(-1.0 + 1e-6, min(1.0 - 1e-6, dot))
        theta = math.acos(dot)
        sin_theta = math.sin(theta)

        if sin_theta < self.eps:
            return [(1.0 - alpha) * a + alpha * b for a, b in zip(v0, v1)]

        w0 = math.sin((1.0 - alpha) * theta) / sin_theta
        w1 = math.sin(alpha * theta) / sin_theta
        return [w0 * a + w1 * b for a, b in zip(v0, v1)]

    @torch.no_grad()
    def _find_best_alpha(self, model, inputs, targets, criterion, v0, v1):
        saved = [p.data.clone() for p in self._all_params()]

        best_alpha = self.alpha
        best_loss  = -float("inf")

        for a in np.arange(0.0, self.alpha_max + self.eps, self.alpha_delta):
            direction = self._slerp(v0, v1, float(a))
            for p, b, d in zip(self._all_params(), self._backup, direction):
                p.data.copy_(b + self.rho_max * d)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss_val = criterion(model(inputs), targets).item()

            if loss_val > best_loss:
                best_loss  = loss_val
                best_alpha = float(a)

        for p, s in zip(self._all_params(), saved):
            p.data.copy_(s)

        return best_alpha

    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        self.base_optimizer.step()

    def zero_grad(self, set_to_none: bool = True):
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.base_optimizer.load_state_dict(state_dict)