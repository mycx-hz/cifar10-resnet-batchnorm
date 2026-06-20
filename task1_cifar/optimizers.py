"""Custom optimizers implemented from scratch (assignment task 1.5(c)).

`SGDMomentum` re-implements SGD with momentum, Nesterov option, and decoupled /
coupled weight decay using only tensor ops (no torch.optim internals besides the
base `Optimizer` book-keeping). This satisfies "implement an optimizer for your
full model by yourself".

We also provide `AdamCustom` so a hand-written adaptive optimizer can be
compared against the built-in torch.optim ones.
"""
import torch
from torch.optim.optimizer import Optimizer


class SGDMomentum(Optimizer):
    r"""SGD with (Nesterov) momentum and L2 / decoupled weight decay.

    Update (heavy-ball momentum, coupled weight decay):
        g_t   = grad + wd * w                      (if not decoupled)
        v_t   = mu * v_{t-1} + g_t
        w_t   = w_{t-1} - lr * (g_t + mu * v_t)    (Nesterov)
                       or  - lr * v_t              (classic)
    Decoupled weight decay applies  w <- w - lr*wd*w  separately (AdamW style).
    """

    def __init__(self, params, lr=0.1, momentum=0.9, weight_decay=0.0,
                 nesterov=False, decoupled_wd=False):
        if lr < 0.0:
            raise ValueError(f"invalid lr: {lr}")
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                        nesterov=nesterov, decoupled_wd=decoupled_wd)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]
            decoupled = group["decoupled_wd"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0 and not decoupled:
                    g = g.add(p, alpha=wd)

                if mu != 0:
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.clone(g).detach()
                        state["momentum_buffer"] = buf
                    else:
                        buf.mul_(mu).add_(g)
                    d_p = g.add(buf, alpha=mu) if nesterov else buf
                else:
                    d_p = g

                if wd != 0 and decoupled:
                    p.mul_(1 - lr * wd)
                p.add_(d_p, alpha=-lr)
        return loss


class AdamCustom(Optimizer):
    """Hand-written Adam (with optional decoupled weight decay, i.e. AdamW)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, decoupled_wd=True):
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay, decoupled_wd=decoupled_wd)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            decoupled = group["decoupled_wd"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0 and not decoupled:
                    g = g.add(p, alpha=wd)

                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                m, v = state["exp_avg"], state["exp_avg_sq"]
                state["step"] += 1
                t = state["step"]

                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)

                bias_c1 = 1 - b1 ** t
                bias_c2 = 1 - b2 ** t
                denom = (v.sqrt() / (bias_c2 ** 0.5)).add_(eps)

                if wd != 0 and decoupled:
                    p.mul_(1 - lr * wd)
                step_size = lr / bias_c1
                p.addcdiv_(m, denom, value=-step_size)
        return loss


def build_optimizer(name, params, lr, weight_decay=0.0, momentum=0.9):
    """Factory mapping a name to either a torch.optim or a custom optimizer."""
    name = name.lower()
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum,
                               weight_decay=weight_decay, nesterov=True)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    # ---- custom (hand-written) ----
    if name == "custom_sgd":
        return SGDMomentum(params, lr=lr, momentum=momentum,
                           weight_decay=weight_decay, nesterov=True)
    if name == "custom_adam":
        return AdamCustom(params, lr=lr, weight_decay=weight_decay, decoupled_wd=True)
    raise ValueError(f"unknown optimizer: {name}")
