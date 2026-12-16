"""ANI-2x energy and dE/dr for H2O with one O-H bond length r as the only variable.

Geometry: O at origin, H1 at (r,0,0), H2 fixed at d=0.9572 A, H-O-H angle 104.52 deg
(H1 moves along the O-H1 bond, so the H-O-H angle stays fixed while H1's and H2's
angles change). All of ANI-2x's AEV terms are written explicitly (radial + angular),
so auto_LiRPA can bound them; dE/dr is propagated alongside the value with forward-mode
dual numbers, giving a plain boundable graph for the derivative too.

Guards of the form relu(x - c) + c are identities wherever x >= c; every guard below
uses a c that the true value provably exceeds on the certified range, so they only stop
loose intermediate bounds from leaving a function's domain (log, sqrt).
"""
import math, os
os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")
import torch, torch.nn as nn
from ani_dimer import ani2x, celu, dcelu, HARTREE_EV

D_OH = 0.9572
THETA0 = math.radians(104.52)


# ---------------- dual numbers: (value, d/dr) ----------------
def dmul(a, b): return (a[0] * b[0], a[1] * b[0] + a[0] * b[1])
def dadd(a, b): return (a[0] + b[0], a[1] + b[1])
def dscale(a, s): return (a[0] * s, a[1] * s)
def dexp(a):
    e = torch.exp(a[0]); return (e, e * a[1])
def dcos(a): return (torch.cos(a[0]), -torch.sin(a[0]) * a[1])
def dsqrt_guard(a, c):
    s = torch.sqrt(torch.relu(a[0] - c) + c); return (s, a[1] * 0.5 / s)
def ddiv(a, b): return (a[0] / b[0], (a[1] * b[0] - a[0] * b[1]) / (b[0] * b[0]))
def dlog_guard(a, c):
    x = torch.relu(a[0] - c) + c; return (torch.log(x), a[1] / x)
def const(v, like): return (torch.zeros_like(like) + v, torch.zeros_like(like))


class Water1D(nn.Module):
    def __init__(self, deriv=False):
        super().__init__()
        m = ani2x(); self.syms = list(m.symbols)
        aev = m.potentials.nnp.aev_computer
        R, A = aev.radial, aev.angular
        self.etaR, self.rcR = float(R.eta), float(R.cutoff)
        self.register_buffer("shR", R.shifts.detach().clone().view(1, -1))       # 16
        self.etaA, self.rcA, self.zeta = float(A.eta), float(A.cutoff), float(A.zeta)
        self.register_buffer("shA", A.shifts.detach().clone().view(1, -1))       # 8
        self.register_buffer("sec", A.sections.detach().clone().view(1, -1))     # 4
        ns = len(self.syms); self.nrad = 16; self.radlen = ns * 16
        triu = torch.zeros(ns, ns, dtype=torch.long)
        i1, i2 = torch.triu_indices(ns, ns); triu[i1, i2] = torch.arange(len(i1)); triu[i2, i1] = torch.arange(len(i1))
        self.triu = triu
        self.members = nn.ModuleList([nn.ModuleDict({k: mm.atomics[k] for k in ('H', 'O')})
                                      for mm in m.potentials.nnp.neural_networks.members])
        for mm in self.members:
            for net in mm.values():
                for p in net.parameters(): p.requires_grad_(False)
        self.deriv = deriv
        self.iH, self.iO = self.syms.index("H"), self.syms.index("O")

    # ---- AEV pieces (dual) ----
    def fc(self, r, rc):
        return (0.5 * torch.cos(r[0] * (math.pi / rc)) + 0.5,
                -0.5 * (math.pi / rc) * torch.sin(r[0] * (math.pi / rc)) * r[1])

    def radial(self, r):  # 16 feats
        g = dexp(dscale(dmul((r[0] - self.shR, r[1].expand(-1, 16)), (r[0] - self.shR, r[1].expand(-1, 16))), -self.etaR))
        return dscale(dmul(g, self.fc(r, self.rcR)), 0.25)

    def angular(self, rij, rik, cos):  # 32 feats, ordered shift-major (8) x section (4)
        # angle part: 2*((1+cos(acos(0.95c) - th_s))/2)^zeta, with
        # cos(acos(0.95c)-th_s) = 0.95c cos th_s + sqrt(1-0.9025c^2) sin th_s
        c95 = dscale(cos, 0.95)
        s = dsqrt_guard(dadd(const(1.0, cos[0]), dscale(dmul(cos, cos), -0.9025)), 0.09)   # true >= 0.0975
        cs, ss = torch.cos(self.sec), torch.sin(self.sec)
        cd = (c95[0] * cs + s[0] * ss, c95[1] * cs + s[1] * ss)                             # (B,4)
        base = dscale(dadd(cd, const(1.0, cd[0])), 0.5)                                    # true >= 0.122
        lg = dlog_guard(base, 0.1)
        ang = dscale(dexp(dscale(lg, self.zeta)), 2.0)
        mean = dscale(dadd(rij, rik), 0.5)
        dm = (mean[0] - self.shA, mean[1].expand(-1, 8))
        rad = dexp(dscale(dmul(dm, dm), -self.etaA))                                       # (B,8)
        fcs = dmul(self.fc(rij, self.rcA), self.fc(rik, self.rcA))
        rad = dmul(rad, (fcs[0].expand(-1, 8), fcs[1].expand(-1, 8)))
        v = (rad[0].unsqueeze(2) * ang[0].unsqueeze(1)).reshape(-1, 32)
        dv = (rad[1].unsqueeze(2) * ang[0].unsqueeze(1) + rad[0].unsqueeze(2) * ang[1].unsqueeze(1)).reshape(-1, 32)
        return (v, dv)

    # ---- network on sparse AEV ----
    def atom_net(self, net, blocks):
        """blocks: list of (start_col, dual_features). Returns (E, dE/dr) of one atomic net."""
        L0 = net.layers[0]
        z = (L0.bias.view(1, -1), 0.0)
        zv, zd = L0.bias.view(1, -1), 0.0
        for start, (f, df) in blocks:
            W = L0.weight[:, start:start + f.shape[1]]
            zv = zv + f @ W.T; zd = zd + df @ W.T
        h, dh = celu(zv), dcelu(zv) * zd
        for L in [net.layers[1], net.layers[2]]:
            zv = L(h); zd = dh @ L.weight.T
            h, dh = celu(zv), dcelu(zv) * zd
        Lf = net.final_layer
        return Lf(h), dh @ Lf.weight.T

    def forward(self, rin):
        r = (rin, torch.ones_like(rin))
        d = const(D_OH, rin)
        c0 = math.cos(THETA0)
        # H1-H2 distance
        r12 = dsqrt_guard(dadd(dadd(dmul(r, r), const(D_OH**2, rin)), dscale(r, -2 * D_OH * c0)), 0.5)  # true >= 0.85
        # cosines of the angles at H1 (between O and H2) and at H2 (between O and H1)
        cos_h1 = ddiv(dadd(dadd(dmul(r, r), dmul(r12, r12)), const(-D_OH**2, rin)), dscale(dmul(r, r12), 2.0))
        cos_h2 = ddiv(dadd(dadd(const(D_OH**2, rin), dmul(r12, r12)), dscale(dmul(r, r), -1.0)), dscale(r12, 2.0 * D_OH))
        cos_o = const(c0, rin)
        H, O = self.iH, self.iO
        R = lambda sp: sp * 16
        A = lambda a, b: self.radlen + int(self.triu[a, b]) * 32
        gr, gd, g12 = self.radial(r), self.radial(d), self.radial(r12)
        blocks = {
            "O":  [(R(H), dadd(gr, gd)), (A(H, H), self.angular(r, d, cos_o))],
            "H1": [(R(O), gr), (R(H), g12), (A(H, O), self.angular(r, r12, cos_h1))],
            "H2": [(R(O), gd), (R(H), g12), (A(H, O), self.angular(d, r12, cos_h2))],
        }
        sp = {"O": "O", "H1": "H", "H2": "H"}
        Ev, Ed = 0.0, 0.0
        for atomics in self.members:
            for atom, bl in blocks.items():
                v, dv = self.atom_net(atomics[sp[atom]], bl)
                Ev, Ed = Ev + v, Ed + dv
        n = len(self.members)
        return (Ed / n) * HARTREE_EV if self.deriv else (Ev / n) * HARTREE_EV


def torchani_water(r):
    m = ani2x(); Z = {s: int(z) for s, z in zip(m.symbols, m.atomic_numbers)}
    n = len(r); species = torch.tensor([[Z["O"], Z["H"], Z["H"]]]).repeat(n, 1)
    coords = torch.zeros(n, 3, 3); coords[:, 1, 0] = r.view(-1)
    coords[:, 2, 0] = D_OH * math.cos(THETA0); coords[:, 2, 1] = D_OH * math.sin(THETA0)
    with torch.no_grad():
        return (m((species, coords)).energies * HARTREE_EV).view(-1, 1)
