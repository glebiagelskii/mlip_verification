"""Isotropic compression of diamond: boundable ANI energy per atom E(s) and dE/ds.

All atoms of diamond are equivalent and isotropic scaling (positions and cell by s) keeps
every angle fixed, so the energy per atom is one carbon network applied to an AEV built
from neighbour shells at distances s*d_j. Identical (d_j, d_k, cos theta_jk) angular
triplets are grouped with multiplicities; radial shells likewise.

Cutoffs must be *exactly* zero beyond r_c because neighbours enter as s shrinks:
  * cosine cutoff: evaluated at m = min(r, r_c) = r_c - relu(r_c - r); exact, and its
    derivative -0.5 pi/r_c sin(pi m/r_c) * dr vanishes automatically for r >= r_c;
  * smooth cutoff (ANI-2xr): exp(1 - 1/max(eps', 1-u)) with u = (m/r_c)^2 and
    eps' = 1e-3. TorchANI clamps at 1e-10; both give exp(-999) or smaller, i.e. exactly
    0 in float32, in the only region where they differ.
The xTB repulsion (ANI-2xr) adds 0.5 * sum_j E_rep(s d_j) per atom.
"""
import math, itertools, os
os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")
import numpy as np, torch, torch.nn as nn
from ani_dimer import HARTREE_EV
from ani_water_generic import gelu, dgelu, celu, dcelu, BOHR

A0 = 3.567  # diamond lattice constant (A)


def diamond_neighbors(rmax):
    """Vectors from an atom at the origin to all diamond-lattice atoms within rmax."""
    basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0],
                      [.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]]) * A0
    n = int(math.ceil(rmax / A0)) + 1
    pts = []
    for i, j, k in itertools.product(range(-n, n + 1), repeat=3):
        pts.append(basis + A0 * np.array([i, j, k]))
    pts = np.concatenate(pts); d = np.linalg.norm(pts, axis=1)
    return pts[(d > 1e-6) & (d <= rmax)]


class DiamondANI(nn.Module):
    def __init__(self, model, s_min, deriv=False):
        super().__init__()
        nnp = model.potentials.nnp; R, A = nnp.aev_computer.radial, nnp.aev_computer.angular
        self.syms = list(model.symbols); iC = self.syms.index("C")
        self.etaR, self.rcR = float(R.eta), float(R.cutoff)
        self.etaA, self.rcA, self.zeta = float(A.eta), float(A.cutoff), float(A.zeta)
        self.register_buffer("shR", R.shifts.detach().clone().view(1, 1, -1))
        self.register_buffer("shA", A.shifts.detach().clone().view(1, 1, -1))
        self.register_buffer("sec", A.sections.detach().clone().view(1, 1, -1))
        self.nR, self.nA = R.shifts.numel(), A.shifts.numel()
        self.smooth = type(R.cutoff_fn).__name__ == "CutoffSmooth"
        ns = len(self.syms)
        triu = torch.zeros(ns, ns, dtype=torch.long); i1, i2 = torch.triu_indices(ns, ns)
        triu[i1, i2] = torch.arange(len(i1)); triu[i2, i1] = torch.arange(len(i1))
        self.colR = iC * self.nR; self.colA = ns * self.nR + int(triu[iC, iC]) * 4 * self.nA
        pots = dict(model.potentials.named_children())
        self.rep = None
        if "repulsion_xtb" in pots:
            rp = pots["repulsion_xtb"]
            self.rep = (float(rp.y_ab[iC, iC]), float(rp.sqrt_alpha_ab[iC, iC]), float(rp.k_rep_ab[iC, iC]))
            self.rep_rc = float(rp.cutoff)
        # neighbour shells (radial + repulsion) and angular triplet classes
        rc_max = max(self.rcR, self.rep_rc if self.rep else 0.0)
        nb = diamond_neighbors(rc_max / s_min); d = np.linalg.norm(nb, axis=1)
        dr, cr = np.unique(np.round(d, 5), return_counts=True)
        self.register_buffer("dR", torch.tensor(dr, dtype=torch.float32).view(1, -1, 1))
        self.register_buffer("mR", torch.tensor(cr, dtype=torch.float32).view(1, -1, 1))
        na = nb[d <= self.rcA / s_min]; da = np.linalg.norm(na, axis=1)
        J, K = np.triu_indices(len(na), k=1)
        cos = np.sum(na[J] * na[K], 1) / (da[J] * da[K])
        lo, hi = np.minimum(da[J], da[K]), np.maximum(da[J], da[K])
        keys = np.stack([np.round(lo, 5), np.round(hi, 5), np.round(cos, 6)], 1)
        uk, ca = np.unique(keys, axis=0, return_counts=True)
        self.register_buffer("dj", torch.tensor(uk[:, 0], dtype=torch.float32).view(1, -1, 1))
        self.register_buffer("dk", torch.tensor(uk[:, 1], dtype=torch.float32).view(1, -1, 1))
        self.register_buffer("cA", torch.tensor(uk[:, 2], dtype=torch.float32).view(1, -1, 1))
        self.register_buffer("mA", torch.tensor(ca, dtype=torch.float32).view(1, -1, 1))
        self.members = nn.ModuleList([mm.atomics["C"] for mm in nnp.neural_networks.members])
        act = type(self.members[0].activation).__name__
        self.act, self.dact = (gelu, dgelu) if act == "GELU" else (celu, dcelu)
        for p in self.parameters(): p.requires_grad_(False)
        self.deriv = deriv
        self.info = dict(n_radial_shells=len(dr), n_neighbors=len(nb), n_angular_classes=len(uk),
                         n_angular_pairs=len(J))

    def fc(self, r, dr, rc):
        """Exact cutoff value and d/ds; r, dr same shape."""
        m = rc - torch.relu(rc - r)
        if not self.smooth:
            return 0.5 * torch.cos(m * (math.pi / rc)) + 0.5, -0.5 * (math.pi / rc) * torch.sin(m * (math.pi / rc)) * dr
        u = (m / rc) ** 2
        om = torch.relu(1.0 - u - 1e-3) + 1e-3
        f = torch.exp(1.0 - 1.0 / om)
        return f, f * (-(2.0 * m / rc**2) * dr) / (om * om)

    def forward(self, s):                     # s: (B,1)
        s3 = s.view(-1, 1, 1)
        # ---- radial: sum_j m_j * 0.25 exp(-eta (s d_j - mu)^2) fc(s d_j)
        r = s3 * self.dR; dr = self.dR.expand_as(r)
        x = r - self.shR; g = torch.exp(-self.etaR * torch.relu(x * x))
        dg = g * (-2.0 * self.etaR * x) * dr
        f, df = self.fc(r, dr, self.rcR)
        Rv = (0.25 * self.mR * g * f).sum(1); Rd = (0.25 * self.mR * (dg * f + g * df)).sum(1)
        # ---- angular: cos fixed; radial part depends on s
        base = 0.5 * (1.0 + 0.95 * self.cA * torch.cos(self.sec)
                      + torch.sqrt(1.0 - 0.9025 * self.cA * self.cA) * torch.sin(self.sec))   # constant
        ang = 2.0 * base ** self.zeta                                                          # (1,C,4)
        rj, rk = s3 * self.dj, s3 * self.dk
        mean = 0.5 * (rj + rk); dmean = 0.5 * (self.dj + self.dk)
        y = mean - self.shA; ra = torch.exp(-self.etaA * torch.relu(y * y))
        dra = ra * (-2.0 * self.etaA * y) * dmean
        fj, dfj = self.fc(rj, self.dj.expand_as(rj), self.rcA)
        fk, dfk = self.fc(rk, self.dk.expand_as(rk), self.rcA)
        ff, dff = fj * fk, dfj * fk + fj * dfk
        radp, dradp = ra * ff, dra * ff + ra * dff                                             # (B,C,8)
        Av = (self.mA.unsqueeze(3) * radp.unsqueeze(3) * ang.unsqueeze(2)).sum(1).reshape(s.shape[0], -1)
        Ad = (self.mA.unsqueeze(3) * dradp.unsqueeze(3) * ang.unsqueeze(2)).sum(1).reshape(s.shape[0], -1)
        # ---- carbon network on the sparse AEV, ensemble mean
        Ev, Ed = 0.0, 0.0
        for net in self.members:
            L0 = net.layers[0]
            WR = L0.weight[:, self.colR:self.colR + self.nR]; WA = L0.weight[:, self.colA:self.colA + 4 * self.nA]
            zv = Rv @ WR.T + Av @ WA.T; zd = Rd @ WR.T + Ad @ WA.T
            if L0.bias is not None: zv = zv + L0.bias
            h, dh = self.act(zv), self.dact(zv) * zd
            for L in list(net.layers)[1:]:
                zv = L(h); zd = dh @ L.weight.T; h, dh = self.act(zv), self.dact(zv) * zd
            Ev = Ev + net.final_layer(h); Ed = Ed + dh @ net.final_layer.weight.T
        n = len(self.members); Ev, Ed = Ev / n, Ed / n
        if self.rep is not None:              # 0.5 * sum_j E_rep(s d_j) per atom (Hartree)
            y_, sa, k = self.rep
            rb = r * BOHR; drb = dr * BOHR
            rbk = torch.exp(k * torch.log(torch.relu(rb - 0.05) + 0.05)); drbk = k * rbk / rb * drb
            e = torch.exp(-sa * rbk); de = -sa * e * drbk
            v = y_ / rb * e; dv = -y_ / (rb * rb) * drb * e + y_ / rb * de
            f, df = self.fc(r, dr, self.rep_rc)
            Ev = Ev + 0.5 * (self.mR * v * f).sum(1); Ed = Ed + 0.5 * (self.mR * (dv * f + v * df)).sum(1)
        return (Ed if self.deriv else Ev) * HARTREE_EV


def torchani_diamond(model, s, ncell=3):
    """Reference energy per atom from TorchANI's periodic calculation (ncell^3 conventional cells)."""
    Z = {sy: int(z) for sy, z in zip(model.symbols, model.atomic_numbers)}
    basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0],
                      [.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]])
    pos = np.concatenate([basis + np.array(ijk) for ijk in itertools.product(range(ncell), repeat=3)]) * A0
    out = []
    for si in s.view(-1).tolist():
        c = torch.tensor(pos * si, dtype=torch.float32).unsqueeze(0)
        sp = torch.full((1, len(pos)), Z["C"])
        cell = torch.eye(3) * A0 * ncell * si
        with torch.no_grad():
            e = model((sp, c), cell=cell, pbc=torch.tensor([True, True, True])).energies
        out.append(float(e) / len(pos) * HARTREE_EV)
    return torch.tensor(out).view(-1, 1)
