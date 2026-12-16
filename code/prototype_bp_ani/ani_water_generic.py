"""Boundable energy and dE/dr for H2O with one O-H bond length r variable, for any
TorchANI ANI-style model: ANI-2x (cosine cutoff, CELU, biases) or ANI-2xr (smooth
cutoff, GELU, no biases, plus xTB repulsion).

Geometry and conventions as in ani_water.py (O at origin, H1 at (r,0,0), H2 fixed at
0.9572 A, H-O-H 104.52 deg). Guards relu(x - c) + c are exact identities on the
certified range (they only keep loose intermediate bounds inside log/sqrt domains).
"""
import math, os
os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")
import torch, torch.nn as nn
from ani_dimer import HARTREE_EV
from ani_water import (dmul, dadd, dscale, dexp, dsqrt_guard, ddiv, dlog_guard, const,
                       D_OH, THETA0)

BOHR = 1.8897261258369282          # Angstrom -> Bohr
S2, S2P = math.sqrt(2.0), math.sqrt(2.0 * math.pi)


def gelu(x): return 0.5 * x * (1.0 + torch.erf(x / S2))
def dgelu(x): return 0.5 * (1.0 + torch.erf(x / S2)) + x * torch.exp(-0.5 * torch.relu(x * x)) / S2P  # relu: x*x>=0 exactly
def celu(x): return torch.relu(x) + 0.1 * (torch.exp(-torch.relu(-x) / 0.1) - 1.0)
def dcelu(x): return torch.exp(-torch.relu(-x) / 0.1)


class WaterGeneric(nn.Module):
    def __init__(self, model, deriv=False):
        super().__init__()
        self.syms = list(model.symbols)
        nnp = model.potentials.nnp
        R, A = nnp.aev_computer.radial, nnp.aev_computer.angular
        self.etaR, self.rcR = float(R.eta), float(R.cutoff)
        self.etaA, self.rcA, self.zeta = float(A.eta), float(A.cutoff), float(A.zeta)
        self.register_buffer("shR", R.shifts.detach().clone().view(1, -1))
        self.register_buffer("shA", A.shifts.detach().clone().view(1, -1))
        self.register_buffer("sec", A.sections.detach().clone().view(1, -1))
        self.nR, self.nA = self.shR.shape[1], self.shA.shape[1]
        self.smooth = type(R.cutoff_fn).__name__ == "CutoffSmooth"
        ns = len(self.syms); self.radlen = ns * self.nR
        triu = torch.zeros(ns, ns, dtype=torch.long)
        i1, i2 = torch.triu_indices(ns, ns); triu[i1, i2] = torch.arange(len(i1)); triu[i2, i1] = torch.arange(len(i1))
        self.triu = triu
        self.members = nn.ModuleList([nn.ModuleDict({k: mm.atomics[k] for k in ("H", "O")})
                                      for mm in nnp.neural_networks.members])
        act = type(self.members[0]["H"].activation).__name__
        self.act, self.dact = (gelu, dgelu) if act == "GELU" else (celu, dcelu)
        self.rep = None
        pots = dict(model.potentials.named_children())
        if "repulsion_xtb" in pots:
            rp = pots["repulsion_xtb"]; iH, iO = self.syms.index("H"), self.syms.index("O")
            self.rep = {pair: (float(rp.y_ab[a, b]), float(rp.sqrt_alpha_ab[a, b]), float(rp.k_rep_ab[a, b]))
                        for pair, (a, b) in {"OH": (iO, iH), "HH": (iH, iH)}.items()}
            self.rep_rc = float(rp.cutoff)
        for p in self.parameters(): p.requires_grad_(False)
        self.deriv = deriv

    # ---- cutoff functions (dual) ----
    def fc(self, r, rc):
        if not self.smooth:
            return (0.5 * torch.cos(r[0] * (math.pi / rc)) + 0.5,
                    -0.5 * (math.pi / rc) * torch.sin(r[0] * (math.pi / rc)) * r[1])
        # exp(1 - 1/(1-u)), u = (r/rc)^2 ; all certified r are << rc so 1-u > 0.5
        u = (r[0] / rc) ** 2; du = 2.0 * r[0] / rc**2 * r[1]
        # true 1-u >= 0.83 for every distance in the certified geometries (r12 <= 1.45 A,
        # rc >= 3.5 A), so this guard is an exact identity there
        om = torch.relu(1.0 - u - 0.5) + 0.5
        f = torch.exp(1.0 - 1.0 / om)
        return (f, f * (-du / (om * om)))

    def radial(self, r):
        n = self.nR; dr = (r[0] - self.shR, r[1].expand(-1, n))
        sq = dmul(dr, dr); sq = (torch.relu(sq[0]), sq[1])        # squares are >= 0: exact
        g = dexp(dscale(sq, -self.etaR))
        return dscale(dmul(g, self.fc(r, self.rcR)), 0.25)

    def angular(self, rij, rik, cos):
        c95 = dscale(cos, 0.95)
        s = dsqrt_guard(dadd(const(1.0, cos[0]), dscale(dmul(cos, cos), -0.9025)), 0.09)
        cs, ss = torch.cos(self.sec), torch.sin(self.sec)
        cd = (c95[0] * cs + s[0] * ss, c95[1] * cs + s[1] * ss)
        base = dscale(dadd(cd, const(1.0, cd[0])), 0.5)
        ang = dscale(dexp(dscale(dlog_guard(base, 0.1), self.zeta)), 2.0)
        mean = dscale(dadd(rij, rik), 0.5); n = self.nA
        dm = (mean[0] - self.shA, mean[1].expand(-1, n))
        sq = dmul(dm, dm); sq = (torch.relu(sq[0]), sq[1])
        rad = dexp(dscale(sq, -self.etaA))
        fcs = dmul(self.fc(rij, self.rcA), self.fc(rik, self.rcA))
        rad = dmul(rad, (fcs[0].expand(-1, n), fcs[1].expand(-1, n)))
        v = (rad[0].unsqueeze(2) * ang[0].unsqueeze(1)).reshape(-1, 4 * n)
        dv = (rad[1].unsqueeze(2) * ang[0].unsqueeze(1) + rad[0].unsqueeze(2) * ang[1].unsqueeze(1)).reshape(-1, 4 * n)
        return (v, dv)

    def atom_net(self, net, blocks):
        L0 = net.layers[0]
        zv = 0.0 if L0.bias is None else L0.bias.view(1, -1); zd = 0.0
        for start, (f, df) in blocks:
            W = L0.weight[:, start:start + f.shape[1]]
            zv = zv + f @ W.T; zd = zd + df @ W.T
        h, dh = self.act(zv), self.dact(zv) * zd
        for L in list(net.layers)[1:]:
            zv = L(h); zd = dh @ L.weight.T
            h, dh = self.act(zv), self.dact(zv) * zd
        Lf = net.final_layer
        return Lf(h), dh @ Lf.weight.T

    def rep_pair(self, r, key):
        """xTB repulsion y/rb * exp(-sqrt(alpha) * rb^k) * fc_smooth(r), rb = r in Bohr (Hartree)."""
        y, sa, k = self.rep[key]
        rb = dscale(r, BOHR)
        rbk = dexp(dscale(dlog_guard(rb, 0.05), k)) if k != 1.0 else rb   # true rb >= 0.09 Bohr
        e = dexp(dscale(rbk, -sa))
        val = dmul(ddiv(const(y, r[0]), rb), e)
        u = (r[0] / self.rep_rc) ** 2; om = torch.relu(1.0 - u - 0.5) + 0.5   # exact identity here
        f = torch.exp(1.0 - 1.0 / om); fcd = (f, f * (-(2.0 * r[0] / self.rep_rc**2 * r[1]) / (om * om)))
        return dmul(val, fcd)

    def forward(self, rin):
        r = (rin, torch.ones_like(rin)); d = const(D_OH, rin); c0 = math.cos(THETA0)
        r12 = dsqrt_guard(dadd(dadd(dmul(r, r), const(D_OH**2, rin)), dscale(r, -2 * D_OH * c0)), 0.5)
        cos_h1 = ddiv(dadd(dadd(dmul(r, r), dmul(r12, r12)), const(-D_OH**2, rin)), dscale(dmul(r, r12), 2.0))
        cos_h2 = ddiv(dadd(dadd(const(D_OH**2, rin), dmul(r12, r12)), dscale(dmul(r, r), -1.0)), dscale(r12, 2.0 * D_OH))
        cos_o = const(c0, rin)
        H, O = self.syms.index("H"), self.syms.index("O")
        R = lambda s: s * self.nR
        A = lambda a, b: self.radlen + int(self.triu[a, b]) * 4 * self.nA
        gr, gd, g12 = self.radial(r), self.radial(d), self.radial(r12)
        blocks = {"O": [(R(H), dadd(gr, gd)), (A(H, H), self.angular(r, d, cos_o))],
                  "H1": [(R(O), gr), (R(H), g12), (A(H, O), self.angular(r, r12, cos_h1))],
                  "H2": [(R(O), gd), (R(H), g12), (A(H, O), self.angular(d, r12, cos_h2))]}
        sp = {"O": "O", "H1": "H", "H2": "H"}
        Ev, Ed = 0.0, 0.0
        for atomics in self.members:
            for atom, bl in blocks.items():
                v, dv = self.atom_net(atomics[sp[atom]], bl); Ev, Ed = Ev + v, Ed + dv
        n = len(self.members); Ev, Ed = Ev / n, Ed / n
        if self.rep is not None:   # O-H1 and H1-H2 vary with r; O-H2 is constant
            for rr, key in [(r, "OH"), (r12, "HH"), (d, "OH")]:
                e = self.rep_pair(rr, key); Ev, Ed = Ev + e[0], Ed + e[1]
        return Ed * HARTREE_EV if self.deriv else Ev * HARTREE_EV


def torchani_water_model(model, r):
    Z = {s: int(z) for s, z in zip(model.symbols, model.atomic_numbers)}
    n = len(r); species = torch.tensor([[Z["O"], Z["H"], Z["H"]]]).repeat(n, 1)
    coords = torch.zeros(n, 3, 3); coords[:, 1, 0] = r.view(-1)
    coords[:, 2, 0] = D_OH * math.cos(THETA0); coords[:, 2, 1] = D_OH * math.sin(THETA0)
    with torch.no_grad():
        return (model((species, coords)).energies * HARTREE_EV).view(-1, 1)
