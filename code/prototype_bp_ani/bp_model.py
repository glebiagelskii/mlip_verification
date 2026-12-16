"""Minimal Behler-Parrinello (BP) potential for a homonuclear system.

Radial G2 symmetry functions with a cosine cutoff, a small tanh MLP per atom,
total energy = sum of atomic energies. Written so every operation (exp, cos,
sin, tanh, sqrt, products) is boundable by auto_LiRPA.

Also provides
  * an explicit dE/dr module for the dimer (so the derivative itself can be
    bounded, giving a monotone-repulsion certificate), and
  * a trimer module parametrised by (r12, r13, theta).
"""
import math
import torch
import torch.nn as nn

RC = 5.0  # cutoff radius (Angstrom)


def morse(r, D=2.0, a=1.5, re=2.0):
    """Reference dimer energy (eV): Morse well with zero at dissociation."""
    return D * (1.0 - torch.exp(-a * (r - re))) ** 2 - D


class Descriptor(nn.Module):
    """G2_k(r) = exp(-eta (r - mu_k)^2) * fc(r),  fc = 0.5 (cos(pi r / rc) + 1).

    Optional extra 'faulty' narrow channel (used to plant a hole)."""

    def __init__(self, n=10, eta=2.0, rmin=0.5, rmax=RC):
        super().__init__()
        self.register_buffer("mu", torch.linspace(rmin, rmax, n).view(1, n))
        self.eta = eta

    def fc(self, r):
        return 0.5 * (torch.cos(math.pi * r / RC) + 1.0)

    def forward(self, r):  # r: (B,1)
        return torch.exp(-self.eta * (r - self.mu) ** 2) * self.fc(r)

    def dforward(self, r):  # d G / d r, shape (B,n)
        g = torch.exp(-self.eta * (r - self.mu) ** 2)
        fc = self.fc(r)
        dfc = -0.5 * math.pi / RC * torch.sin(math.pi * r / RC)
        return g * (-2.0 * self.eta * (r - self.mu)) * fc + g * dfc


class AtomNet(nn.Module):
    def __init__(self, n_in=10, width=24):
        super().__init__()
        self.l1 = nn.Linear(n_in, width)
        self.l2 = nn.Linear(width, width)
        self.l3 = nn.Linear(width, 1)

    def forward(self, g):
        return self.l3(torch.tanh(self.l2(torch.tanh(self.l1(g)))))

    def jvp(self, g, dg):
        """Directional derivative of the atomic energy along dg (explicit chain rule)."""
        h1 = torch.tanh(self.l1(g))
        dh1 = (1.0 - h1 * h1) * (dg @ self.l1.weight.T)
        h2 = torch.tanh(self.l2(h1))
        dh2 = (1.0 - h2 * h2) * (dh1 @ self.l2.weight.T)
        return dh2 @ self.l3.weight.T


class Fault(nn.Module):
    """Planted defect: a narrow radial channel with a corrupted (negative) weight.

    E_fault(r) = -depth * exp(-((r - r_f)/w)^2) * fc(r), added once per atom.
    Mimics an over-flexible basis function fitting a bad label."""

    def __init__(self, r_f=1.2268, w=0.006, depth=6.0):
        super().__init__()
        self.r_f, self.w, self.depth = r_f, w, depth

    def forward(self, r):
        fc = 0.5 * (torch.cos(math.pi * r / RC) + 1.0)
        return -self.depth * torch.exp(-(((r - self.r_f) / self.w) ** 2)) * fc

    def dforward(self, r):
        e = torch.exp(-(((r - self.r_f) / self.w) ** 2))
        fc = 0.5 * (torch.cos(math.pi * r / RC) + 1.0)
        dfc = -0.5 * math.pi / RC * torch.sin(math.pi * r / RC)
        return -self.depth * (e * (-2.0 * (r - self.r_f) / self.w**2) * fc + e * dfc)


class BP(nn.Module):
    def __init__(self, n=10, width=24, fault=None):
        super().__init__()
        self.desc = Descriptor(n)
        self.net = AtomNet(n, width)
        self.fault = fault

    def atom_energy_from_r(self, r):
        e = self.net(self.desc(r))
        if self.fault is not None:
            e = e + self.fault(r)
        return e


class Dimer(nn.Module):
    """E(r) for two identical atoms: 2 * E_atom(G(r)) minus the isolated-atom energy."""

    def __init__(self, bp):
        super().__init__()
        self.bp = bp

    def forward(self, r):
        e0 = self.bp.net(torch.zeros(1, self.bp.desc.mu.shape[1]))
        return 2.0 * (self.bp.atom_energy_from_r(r) - e0)


class DimerDeriv(nn.Module):
    """dE/dr for the dimer, written out explicitly so it can be bounded."""

    def __init__(self, bp):
        super().__init__()
        self.bp = bp

    def forward(self, r):
        d = self.bp.net.jvp(self.bp.desc(r), self.bp.desc.dforward(r))
        if self.bp.fault is not None:
            d = d + self.bp.fault.dforward(r)
        return 2.0 * d


class Trimer(nn.Module):
    """E for three identical atoms.

    distances=False: x = (r12, r13, theta), theta the angle at atom 1 (used for training data).
    distances=True:  x = (r12, r13, r23). A radial-only BP model depends on distances only,
                     so certifying a box in distance space covers every physical triangle in
                     it (plus some non-geometric triples, which only makes the claim stronger)."""

    def __init__(self, bp, distances=False):
        super().__init__()
        self.bp = bp
        self.distances = distances

    def pair_g(self, r):
        return self.bp.desc(r)

    def forward(self, x):
        if self.distances:
            r12, r13, r23 = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        else:
            r12, r13, th = x[:, 0:1], x[:, 1:2], x[:, 2:3]
            r23 = torch.sqrt(r12 * r12 + r13 * r13 - 2.0 * r12 * r13 * torch.cos(th))
        g12, g13, g23 = self.pair_g(r12), self.pair_g(r13), self.pair_g(r23)
        net = self.bp.net
        e = net(g12 + g13) + net(g12 + g23) + net(g13 + g23)
        if self.bp.fault is not None:
            f = self.bp.fault
            e = e + 2.0 * f(r12) + 2.0 * f(r13) + 2.0 * f(r23)  # each pair counted on both atoms
        e0 = net(torch.zeros(1, self.bp.desc.mu.shape[1]))
        return e - 3.0 * e0
