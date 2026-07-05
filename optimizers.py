import math
import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert G.ndim == 2, "Newton-Schulz expects a 2-D matrix"
    a, b, c = 3.4445, -4.7750, 2.0315

    X = G.bfloat16() / (G.norm() + 1e-7)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T

    for _ in range(steps):
        A = X @ X.T
        X = a * X + b * (A @ X) + c * (A @ A @ X)

    if transposed:
        X = X.T

    return X.float()


class Muon(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        lr_scalar: float = 1e-3,
        adamw_wd: float = 0.01,
        adamw_betas: tuple = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            lr_scalar=lr_scalar,
            adamw_wd=adamw_wd,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            lr_scalar = group["lr_scalar"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            adamw_betas = group["adamw_betas"]
            adamw_wd = group["adamw_wd"]
            adamw_eps = group["adamw_eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad

                state = self.state[p]

                if p.ndim >= 2:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                        state["step"] = 0

                    buf = state["momentum_buffer"]
                    state["step"] += 1

                    buf.mul_(beta).add_(g, alpha=1.0 - beta)

                    update = self._get_orthogonal_update(buf, ns_steps)

                    update = update * max(1, p.size(0) / p.size(1)) ** 0.5

                    if wd != 0:
                        p.mul_(1.0 - lr * wd)

                    p.add_(update, alpha=-lr)

                else:
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] = 0

                    state["step"] += 1
                    beta1, beta2 = adamw_betas
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bias_corr1 = 1.0 - beta1 ** state["step"]
                    bias_corr2 = 1.0 - beta2 ** state["step"]
                    step_size = lr_scalar / bias_corr1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_corr2)).add_(adamw_eps)

                    if adamw_wd != 0:
                        p.mul_(1.0 - lr_scalar * adamw_wd)

                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss

    def _get_orthogonal_update(self, buf: torch.Tensor, ns_steps: int) -> torch.Tensor:
        orig_shape = buf.shape
        if buf.ndim > 2:
            G2d = buf.reshape(buf.size(0), -1)
        else:
            G2d = buf
        orth = zeropower_via_newtonschulz5(G2d, steps=ns_steps)
        return orth.reshape(orig_shape)


class HTMuon(Muon):
    def __init__(self, params, p: float = 0.125, **kwargs):
        self.htmuon_p = p
        super().__init__(params, **kwargs)
        for group in self.param_groups:
            group.setdefault("htmuon_p", p)

    def _get_orthogonal_update(self, buf: torch.Tensor, ns_steps: int) -> torch.Tensor:
        orig_shape = buf.shape
        if buf.ndim > 2:
            G2d = buf.reshape(buf.size(0), -1)
        else:
            G2d = buf

        p = self.htmuon_p

        M = G2d.float()
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        S_tilde = S.pow(p)
        M_tilde = U @ torch.diag(S_tilde) @ Vh

        orth = zeropower_via_newtonschulz5(M_tilde, steps=ns_steps)
        return orth.reshape(orig_shape)
