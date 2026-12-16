"""Post-training quantisation of the silicon NEP network, full-cell evaluation and the reference check.

Schemes (network only; descriptor coefficients c_R, c_A and q_scaler stay at full precision):
  fp16, bf16     : every ANN parameter (W0, b0, w1, b_global) rounded to that format
  int8_pc        : W0 symmetric int8 per hidden neuron (output channel), w1 symmetric int8 per tensor,
                   biases kept at full precision (standard PTQ practice)
  int8_pt        : as int8_pc but W0 with one scale for the whole tensor
  int4_pc        : as int8_pc with 4-bit integers (levels -7..7)
Weights are quantised in the nep.txt parameterisation (W0 multiplies q_scaler * q) and stored dequantised.
"""
import copy, math, os, subprocess
import numpy as np, torch
from nep_torch import NEP1
from nep_cert import export_nep

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMES = ["bf16", "fp16", "int8_pc", "int8_pt", "int4_pc"]


def _sym(x, bits, axis=None):
    qmax = 2 ** (bits - 1) - 1
    s = (x.abs().amax(dim=axis, keepdim=True) if axis is not None else x.abs().max()) / qmax
    return torch.round(x / s).clamp(-qmax, qmax) * s


def quantise(T: NEP1, scheme):
    l0, l1 = copy.deepcopy(T.lin0), copy.deepcopy(T.lin1)
    qs = T.lin0.weight.new_tensor(_qscaler(T))
    W0 = T.lin0.weight / qs.view(1, -1); b0 = T.lin0.bias.clone(); w1 = T.lin1.weight.clone(); bg = T.lin1.bias.clone()
    if scheme in ("fp16", "bf16"):
        dt = torch.float16 if scheme == "fp16" else torch.bfloat16
        W0, b0, w1, bg = [t.to(dt).to(torch.float64) for t in (W0, b0, w1, bg)]
    else:
        bits = 8 if scheme.startswith("int8") else 4
        W0 = _sym(W0, bits, axis=1 if scheme.endswith("_pc") else None)
        w1 = _sym(w1, bits)
    with torch.no_grad():
        l0.weight.copy_(W0 * qs.view(1, -1)); l0.bias.copy_(b0); l1.weight.copy_(w1); l1.bias.copy_(bg)
    return l0, l1


def _qscaler(T):
    from nep_torch import read_nep
    return read_nep(T.path)[1]["q_scaler"] if hasattr(T, "path") else read_nep(f"{HERE}/Si_2022_NEP4_3body.txt")[1]["q_scaler"]


def weight_change(T, l0, l1):
    qs = T.lin0.weight.new_tensor(_qscaler(T))
    W0a, W0b = T.lin0.weight / qs, l0.weight / qs
    rel = lambda a, b: float((a - b).norm() / a.norm() * 100)
    return dict(W0_rel_change_pct=rel(W0a, W0b), w1_rel_change_pct=rel(T.lin1.weight, l1.weight),
                W0_max_abs_change=float((W0a - W0b).abs().max()))


def export(T, l0, l1, dst):
    qs = T.lin0.weight.new_tensor(_qscaler(T))
    export_nep(f"{HERE}/Si_2022_NEP4_3body.txt", dst, T, l0, l1, qs)


# ---------------------------------------------------------------- full periodic cells
class Cell:
    """Fixed neighbour topology (minimum image, rc < L/2) for a cubic cell; energy(pos) differentiable."""
    def __init__(self, pos, L, rc=5.0):
        pos = torch.as_tensor(pos, dtype=torch.float64); self.L = L; n = len(pos)
        d = pos[None, :, :] - pos[:, None, :]; d = d - L * torch.round(d / L); r = d.norm(dim=-1)
        nb = (r < rc) & ~torch.eye(n, dtype=torch.bool)
        self.groups = {}
        for i in range(n):
            j = torch.nonzero(nb[i]).view(-1); self.groups.setdefault(len(j), []).append((i, j))

    def site_energies(self, model_fn, pos):
        n = pos.shape[0]; E = pos.new_zeros(n)
        for m, lst in self.groups.items():
            I = torch.tensor([i for i, _ in lst]); J = torch.stack([j for _, j in lst])
            v = pos[J] - pos[I][:, None, :]; v = v - self.L * torch.round(v.detach() / self.L)
            E = E.index_put((I,), model_fn(v).view(-1))
        return E


def model_fn(T, l0=None, l1=None):
    l0 = l0 or T.lin0; l1 = l1 or T.lin1
    return lambda v: l1(torch.tanh(l0(T.descriptors(v)))) + T.eref


def energy_forces(T, cell, pos, l0=None, l1=None):
    p = pos.clone().requires_grad_(True)
    e = cell.site_energies(model_fn(T, l0, l1), p); E = e.sum()
    (g,) = torch.autograd.grad(E, p)
    return e.detach(), -g


def nepref_energies(model_path, pos, L, tmp):
    """Per-atom energies from the official NEP_CPU evaluator (compiled driver)."""
    with open(f"{tmp}.in", "w") as f:
        f.write(f"{len(pos)}\n{L} 0 0 0 {L} 0 0 0 {L}\n")
        for x in np.asarray(pos): f.write(f"0 {x[0]:.17g} {x[1]:.17g} {x[2]:.17g}\n")
    subprocess.run([f"{HERE}/nepref", model_path, f"{tmp}.in", f"{tmp}.out", "55"], check=True)
    return np.array([float(l.split()[0]) for l in open(f"{tmp}.out").read().split("\n")[1:] if l.strip()])
