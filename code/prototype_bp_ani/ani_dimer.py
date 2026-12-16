"""Explicit, auto_LiRPA-boundable ANI-2x dimer energy and dE/dr.

For a dimer only the radial AEV block of the *neighbour's* species is non-zero
(angular terms need two neighbours), so atom a's first layer acts on
W1[:, block(b)] @ G(r). CELU(alpha=0.1) is written exactly as
relu(x) + a*(exp(-relu(-x)/a) - 1), and its derivative as exp(-relu(-x)/a).
Energy is the 8-member ensemble mean, relative to separated atoms, in eV.
"""
import math, os
os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")
import torch, torch.nn as nn
import torchani

HARTREE_EV = 27.211386245988
ALPHA = 0.1
_MODEL = None


def ani2x():
    global _MODEL
    if _MODEL is None:
        _MODEL = torchani.models.ANI2x(periodic_table_index=True).eval()
    return _MODEL


def celu(x):
    return torch.relu(x) + ALPHA * (torch.exp(-torch.relu(-x) / ALPHA) - 1.0)


def dcelu(x):
    return torch.exp(-torch.relu(-x) / ALPHA)


class AtomBranch(nn.Module):
    """One ensemble member's network for atom species s, seeing a neighbour of species t."""

    def __init__(self, atomic, t_idx, n_rad=16):
        super().__init__()
        L0, L1, L2, Lf = atomic.layers[0], atomic.layers[1], atomic.layers[2], atomic.final_layer
        sl = slice(t_idx * n_rad, (t_idx + 1) * n_rad)
        self.W0 = nn.Parameter(L0.weight[:, sl].detach().clone(), requires_grad=False)
        self.b0 = nn.Parameter(L0.bias.detach().clone(), requires_grad=False)
        self.L1, self.L2, self.Lf = L1, L2, Lf
        for p in self.parameters(): p.requires_grad_(False)

    def forward(self, g):
        z0 = g @ self.W0.T + self.b0
        h = celu(z0); z1 = self.L1(h)
        h = celu(z1); z2 = self.L2(h)
        return self.Lf(celu(z2))

    def jvp(self, g, dg):
        z0 = g @ self.W0.T + self.b0
        d = dcelu(z0) * (dg @ self.W0.T)
        z1 = self.L1(celu(z0))
        d = dcelu(z1) * (d @ self.L1.weight.T)
        z2 = self.L2(celu(z1))
        d = dcelu(z2) * (d @ self.L2.weight.T)
        return d @ self.Lf.weight.T


class ANIDimer(nn.Module):
    def __init__(self, sa, sb, deriv=False):
        super().__init__()
        m = ani2x(); syms = list(m.symbols)
        rad = m.potentials.nnp.aev_computer.radial
        self.eta = float(rad.eta); self.rc = float(rad.cutoff)
        self.register_buffer("mu", rad.shifts.detach().clone().view(1, -1))
        members = m.potentials.nnp.neural_networks.members
        ia, ib = syms.index(sa), syms.index(sb)
        self.A = nn.ModuleList([AtomBranch(mm.atomics[sa], ib) for mm in members])
        self.B = nn.ModuleList([AtomBranch(mm.atomics[sb], ia) for mm in members])
        self.deriv = deriv
        z = torch.zeros(1, self.mu.shape[1])
        with torch.no_grad():
            e0 = sum(a(z) + b(z) for a, b in zip(self.A, self.B)) / len(self.A)
        self.register_buffer("e0", e0.detach())

    def G(self, r):
        fc = 0.5 * torch.cos(r * (math.pi / self.rc)) + 0.5
        return 0.25 * torch.exp(-self.eta * (r - self.mu) ** 2) * fc

    def dG(self, r):
        e = 0.25 * torch.exp(-self.eta * (r - self.mu) ** 2)
        fc = 0.5 * torch.cos(r * (math.pi / self.rc)) + 0.5
        dfc = -0.5 * (math.pi / self.rc) * torch.sin(r * (math.pi / self.rc))
        return e * (-2.0 * self.eta * (r - self.mu)) * fc + e * dfc

    def forward(self, r):
        g = self.G(r); n = len(self.A)
        if not self.deriv:
            e = sum(a(g) + b(g) for a, b in zip(self.A, self.B)) / n
            return (e - self.e0) * HARTREE_EV
        dg = self.dG(r)
        d = sum(a.jvp(g, dg) + b.jvp(g, dg) for a, b in zip(self.A, self.B)) / n
        return d * HARTREE_EV


def torchani_dimer(sa, sb, r):
    """Reference: ANI-2x energy of the dimer minus energy at 12 A, in eV."""
    m = ani2x(); Z = {s: int(z) for s, z in zip(m.symbols, m.atomic_numbers)}
    species = torch.tensor([[Z[sa], Z[sb]]]).repeat(len(r), 1)
    coords = torch.zeros(len(r), 2, 3); coords[:, 1, 0] = r.view(-1)
    far = torch.zeros(1, 2, 3); far[0, 1, 0] = 12.0
    with torch.no_grad():
        e = m((species, coords)).energies
        e_far = m((species[:1], far)).energies
    return ((e - e_far) * HARTREE_EV).view(-1, 1)
