"""Toy crystal for certification over a realisable, thermally relevant domain.

One Si atom in diamond silicon. Its environment: 28 neighbours within 5 A (shells of 4, 12, 12
at 2.352, 3.840 and 4.503 A), each displaced by u_j from its lattice site. The domain certified is
{u : the first Nd neighbours have every component in [-delta, delta], the rest are at their sites},
so every point is a real geometry and dimension = 3*Nd.

Reference: Stillinger-Weber Si (Stillinger & Weber, PRB 31, 5262 (1985)), per-atom energy
  E_i = 1/2 sum_j phi2(r_ij) + sum_{j<k} phi3(r_ij, r_ik, theta_jik).
Model: Behler-Parrinello-style per-atom network on 8 radial (all 28 neighbours, 5 A cutoff) and
6 angular (first-shell pairs, 3 A cutoff) descriptors.

Guards relu(x - c) + c are exact identities where x >= c. Two are used:
 * sqrt(|r|^2) with c = 1 A^2 (every neighbour stays > 2 A away for delta <= 0.25 A);
 * the SW cutoff factor exp(gs / (r - a*sigma)) = exp(-gs / t), t = a*sigma - r, evaluated with
   t replaced by max(t, 1e-3) and 0 for r >= a*sigma: where they differ, both are below
   exp(-2.5e3), i.e. exactly 0 in float32.
"""
import math, itertools, numpy as np, torch, torch.nn as nn

A_LAT = 5.431
EPS, SIG, AC, LAM, GAM, AA, BB = 2.1683, 2.0951, 1.80, 21.0, 1.20, 7.049556277, 0.6022245584
RCUT_SW = AC * SIG                                  # 3.7712 A


def neighbours(rmax=5.0):
    basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0],
                      [.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]]) * A_LAT
    pts = np.concatenate([basis + A_LAT * np.array(c) for c in itertools.product(range(-2, 3), repeat=3)])
    d = np.linalg.norm(pts, axis=1); keep = (d > 1e-6) & (d <= rmax)
    pts, d = pts[keep], d[keep]; o = np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0], np.round(d, 4)))
    return torch.tensor(pts[o], dtype=torch.float32)          # (28,3), ordered by shell


R0 = neighbours()
NNB = R0.shape[0]


def _norm(v):                                       # |v| for v (...,3), true |v| >= 2 A
    s = (v * v).sum(-1)
    return torch.sqrt(torch.relu(s - 1.0) + 1.0)


class Env(nn.Module):
    """Maps reduced input u (B, 3*nd) to neighbour vectors (B, 28, 3)."""
    def __init__(self, nd):
        super().__init__(); self.nd = nd
        self.register_buffer("R0", R0.clone())

    def vecs(self, u):
        B = u.shape[0]
        if self.nd == 0: return self.R0.expand(B, -1, -1)
        d = u.view(B, self.nd, 3)
        rest = self.R0[self.nd:].expand(B, -1, -1)
        return torch.cat([self.R0[:self.nd] + d, rest], 1)


class SW(Env):
    """Stillinger-Weber per-atom energy (eV) of the central atom."""
    def __init__(self, nd):
        super().__init__(nd)
        jj, kk = torch.triu_indices(16, 16, 1)         # 3-body pairs among the first 16 (3rd shell never < 4.07 A)
        self.register_buffer("jj", jj); self.register_buffer("kk", kk)

    def forward(self, u):
        v = self.vecs(u); r = _norm(v)
        # two-body, only the first 16 neighbours can come within 3.77 A
        r16 = r[:, :16]
        tt = torch.relu(RCUT_SW - r16 - 1e-3) + 1e-3
        f1 = torch.exp(-SIG / tt)
        phi2 = AA * EPS * (BB * (SIG / r16) ** 4 - 1.0) * f1
        e2 = 0.5 * phi2.sum(1, keepdim=True)
        vj, vk = v[:, self.jj], v[:, self.kk]; rj, rk = r16[:, self.jj], r16[:, self.kk]
        c = (vj * vk).sum(-1) / (rj * rk)
        tj = torch.relu(RCUT_SW - rj - 1e-3) + 1e-3; tk = torch.relu(RCUT_SW - rk - 1e-3) + 1e-3
        phi3 = LAM * EPS * (c + 1.0 / 3.0) ** 2 * torch.exp(-GAM * SIG / tj) * torch.exp(-GAM * SIG / tk)
        return e2 + phi3.sum(1, keepdim=True)


class BPAtom(Env):
    """Per-atom network on radial + angular descriptors."""
    LZ = [(-1, 1), (1, 1), (-1, 2), (1, 2), (-1, 4), (1, 4)]

    def __init__(self, nd, width, feat_mu=None, feat_sd=None):
        super().__init__(nd)
        self.register_buffer("mu", torch.linspace(2.2, 4.8, 8).view(1, 1, -1))
        jj, kk = torch.triu_indices(4, 4, 1); self.register_buffer("jj", jj); self.register_buffer("kk", kk)
        self.register_buffer("fmu", torch.zeros(1, 14) if feat_mu is None else feat_mu)
        self.register_buffer("fsd", torch.ones(1, 14) if feat_sd is None else feat_sd)
        self.net = nn.Sequential(nn.Linear(14, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def features(self, u):
        v = self.vecs(u); r = _norm(v)
        fc5 = 0.5 * torch.cos(math.pi * r / 5.0) + 0.5           # all r < 5 A on the domain
        x = r.unsqueeze(-1) - self.mu
        rad = (torch.exp(-4.0 * x * x) * fc5.unsqueeze(-1)).sum(1)            # (B,8)
        v4, r4 = v[:, :4], r[:, :4]
        fc3 = 0.5 * torch.cos(math.pi * r4 / 3.0) + 0.5
        c = (v4[:, self.jj] * v4[:, self.kk]).sum(-1) / (r4[:, self.jj] * r4[:, self.kk])
        w = fc3[:, self.jj] * fc3[:, self.kk]
        ang = []
        for lam, zeta in self.LZ:
            b = 1.0 + lam * c
            p = b if zeta == 1 else (b * b if zeta == 2 else (b * b) * (b * b))
            ang.append(((2.0 ** (1 - zeta)) * p * w).sum(1, keepdim=True))
        return torch.cat([rad] + ang, 1)

    def forward(self, u):
        return self.net((self.features(u) - self.fmu) / self.fsd)


class Delta(nn.Module):
    """[E_A(u) - E_A(0)] - [E_B(u) - E_B(0)]: difference of energies relative to the perfect lattice."""
    def __init__(self, A, B):
        super().__init__(); self.A, self.B = A, B
        z = torch.zeros(1, 3 * A.nd) if A.nd else torch.zeros(1, 0)
        with torch.no_grad(): self.register_buffer("c", (A(z) - B(z)).view(1, 1))

    def forward(self, u): return self.A(u) - self.B(u) - self.c


def retarget(model, nd):
    """Same weights, viewed on a domain where the first nd neighbours move."""
    m = type(model).__new__(type(model)); nn.Module.__init__(m)
    m.__dict__.update({k: v for k, v in model.__dict__.items() if k not in ("_modules", "_buffers", "_parameters")})
    m._modules, m._buffers, m._parameters = dict(model._modules), dict(model._buffers), dict(model._parameters)
    m.nd = nd
    return m
