"""Boundable ANI energy (and dE/dr1) for one H2O molecule over its full internal-coordinate space.

Variables x = (r1, r2, c): the two O-H lengths (A) and c = cos(H-O-H). O at the origin, H1 on the
x-axis, H2 in the xy-plane. ANI is exactly invariant to rotations, translations, reflections and
permutations of like atoms, so (r1, r2, c) covers every configuration of the monomer.

The dual part is d/dr1 (r2 and c held fixed). One ensemble member (member=k) or the ensemble mean
(member=None). Reuses ani_water_generic.WaterGeneric for every AEV term and guard.
"""
import math, copy
import torch, torch.nn as nn, torch.nn.functional as F
from ani_water_generic import WaterGeneric, HARTREE_EV
from ani_water import dmul, dadd, dscale, dsqrt_guard, ddiv, const

THETA_EQ = math.radians(104.52)
X_REF = (0.9572, 0.9572, math.cos(THETA_EQ))      # shared reference geometry for relative energies


class Water3D(WaterGeneric):
    def __init__(self, model, member=0, deriv=False):
        super().__init__(model, deriv)
        if member is not None:
            self.members = nn.ModuleList([self.members[member]])

    def blocks(self, x):
        r1 = (x[:, 0:1], torch.ones_like(x[:, 0:1]))
        r2 = (x[:, 1:2], torch.zeros_like(x[:, 1:2]))
        c = (x[:, 2:3], torch.zeros_like(x[:, 2:3]))
        # true r12^2 >= r1^2 + r2^2 >= 0.72 on every certified geometry (c <= 0, r2 >= 0.85)
        r12 = dsqrt_guard(dadd(dadd(dmul(r1, r1), dmul(r2, r2)), dscale(dmul(dmul(r1, r2), c), -2.0)), 0.5)
        cos_h1 = ddiv(dadd(dadd(dmul(r1, r1), dmul(r12, r12)), dscale(dmul(r2, r2), -1.0)), dscale(dmul(r1, r12), 2.0))
        cos_h2 = ddiv(dadd(dadd(dmul(r2, r2), dmul(r12, r12)), dscale(dmul(r1, r1), -1.0)), dscale(dmul(r2, r12), 2.0))
        H, O = self.syms.index("H"), self.syms.index("O")
        R = lambda s: s * self.nR
        A = lambda a, b: self.radlen + int(self.triu[a, b]) * 4 * self.nA
        g1, g2, g12 = self.radial(r1), self.radial(r2), self.radial(r12)
        return {"O": [(R(H), dadd(g1, g2)), (A(H, H), self.angular(r1, r2, c))],
                "H1": [(R(O), g1), (R(H), g12), (A(H, O), self.angular(r1, r12, cos_h1))],
                "H2": [(R(O), g2), (R(H), g12), (A(H, O), self.angular(r2, r12, cos_h2))]}, (r1, r2, r12)

    def forward(self, x):
        bl, (r1, r2, r12) = self.blocks(x)
        sp = {"O": "O", "H1": "H", "H2": "H"}
        Ev, Ed = 0.0, 0.0
        for atomics in self.members:
            for atom, b in bl.items():
                v, dv = self.atom_net(atomics[sp[atom]], b); Ev, Ed = Ev + v, Ed + dv
        n = len(self.members); Ev, Ed = Ev / n, Ed / n
        if self.rep is not None:
            for rr, key in [(r1, "OH"), (r2, "OH"), (r12, "HH")]:
                e = self.rep_pair(rr, key); Ev, Ed = Ev + e[0], Ed + e[1]
        return Ed * HARTREE_EV if self.deriv else Ev * HARTREE_EV


def to_xyz(x):
    """(B,3) internal coordinates -> (B,3,3) Cartesian O, H1, H2."""
    s = torch.sqrt(torch.clamp(1 - x[:, 2] ** 2, min=0))
    xyz = torch.zeros(len(x), 3, 3, dtype=x.dtype)
    xyz[:, 1, 0] = x[:, 0]; xyz[:, 2, 0] = x[:, 1] * x[:, 2]; xyz[:, 2, 1] = x[:, 1] * s
    return xyz


# ---------------- CELU difference operator (Lemma 1 with CELU' monotone) ----------------
from auto_LiRPA import register_custom_op
from auto_LiRPA.operators import Bound

ALPHA = 0.1
def _celu(x): return torch.relu(x) + ALPHA * (torch.exp(-torch.relu(-x) / ALPHA) - 1.0)
def _dcelu(x): return torch.exp(-torch.relu(-x) / ALPHA)       # monotone non-decreasing, in (0, 1]


def _relax(sl, su, dl, du):
    """Chords of max(sl d, su d) (upper) and min(sl d, su d) (lower) over [dl, du]."""
    w = (du - dl).clamp(min=1e-12)
    pos, neg = dl >= 0, du <= 0
    kU = torch.where(pos, su, torch.where(neg, sl, (su * du - sl * dl) / w))
    bU = torch.where(pos | neg, torch.zeros_like(dl), su * du - kU * du)
    kL = torch.where(pos, sl, torch.where(neg, su, (sl * du - su * dl) / w))
    bL = torch.where(pos | neg, torch.zeros_like(dl), sl * du - kL * du)
    return kL, bL, kU, bU


def celudiff_range(zl, zu, dl, du):
    return _dcelu(zl + dl.clamp(max=0)), _dcelu(zu + du.clamp(min=0))


class CeluDiffOp(torch.autograd.Function):
    @staticmethod
    def symbolic(g, z, d): return g.op("custom::CeluDiff", z, d)

    @staticmethod
    def forward(ctx, z, d): return _celu(z + d) - _celu(z)


class BoundCeluDiff(Bound):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.requires_input_bounds = [0, 1]

    def forward(self, z, d): return _celu(z + d) - _celu(z)

    def interval_propagate(self, *v):
        lo_hi = lambda t: (t.lower, t.upper) if hasattr(t, "lower") else (t[0], t[1])
        (zl, zu), (dl, du) = lo_hi(v[0]), lo_hi(v[1])
        sl, su = celudiff_range(zl, zu, dl, du)
        c = torch.stack([dl * sl, dl * su, du * sl, du * su])
        lo, hi = c.min(0).values, c.max(0).values
        try:
            from auto_LiRPA.operators.base import Interval
            return Interval(lo, hi)
        except ImportError:
            return lo, hi

    def bound_backward(self, last_lA, last_uA, z, d, **kwargs):
        sl, su = celudiff_range(z.lower, z.upper, d.lower, d.upper)
        kL, bL, kU, bU = _relax(sl, su, d.lower, d.upper)

        def side(A, lower):
            if A is None: return None, 0
            Ap, An = A.clamp(min=0), A.clamp(max=0)
            if lower: k = Ap * kL + An * kU; b = Ap * bL + An * bU
            else: k = Ap * kU + An * kL; b = Ap * bU + An * bL
            return k, b.sum(dim=list(range(2, b.ndim)))
        lA, lb = side(last_lA, True); uA, ub = side(last_uA, False)
        return [(None, None), (lA, uA)], lb, ub


register_custom_op("custom::CeluDiff", BoundCeluDiff)


class DiffWater3D(nn.Module):
    """Delta(x) = [E_P(x) - E_P(x_ref)] - [E_T(x) - E_T(x_ref)] for a member T and an edit P of it
    (same AEV, same architecture), propagating the teacher's activations and the differences."""
    def __init__(self, T: Water3D, P: Water3D, op="explicit"):
        """op='explicit': da = celu(z + dz) - celu(z) with auto_LiRPA's own CELU relaxations;
        op='lemma1': the custom CeluDiff operator (Lemma 1 relaxation)."""
        super().__init__()
        self.T = T
        self.dop = (lambda z, d: _celu(z + d) - _celu(z)) if op == "explicit" else CeluDiffOp.apply
        self.nets = nn.ModuleDict()
        for s in ("H", "O"):
            nt, np_ = T.members[0][s], P.members[0][s]
            Ls_t = list(nt.layers) + [nt.final_layer]; Ls_p = list(np_.layers) + [np_.final_layer]
            for i, (a, b) in enumerate(zip(Ls_t, Ls_p)):
                self.register_buffer(f"{s}W{i}", b.weight.detach().clone())
                self.register_buffer(f"{s}dW{i}", (b.weight - a.weight).detach().clone())
                db = (b.bias - a.bias) if a.bias is not None else torch.zeros(a.weight.shape[0])
                self.register_buffer(f"{s}db{i}", db.detach().clone())
            self.nL = len(Ls_t)
        with torch.no_grad():
            xr = torch.tensor([X_REF], dtype=next(T.parameters()).dtype)
            self.register_buffer("c", (P(xr) - T(xr)).view(1, 1))

    def atom_diff(self, s, blocks):
        net = self.T.members[0][s]; L0 = net.layers[0]
        W, dW, db = getattr(self, f"{s}W0"), getattr(self, f"{s}dW0"), getattr(self, f"{s}db0")
        z = 0.0 if L0.bias is None else L0.bias.view(1, -1); dz = db.view(1, -1)
        for start, (f, _) in blocks:
            sl = slice(start, start + f.shape[1])
            z = z + f @ L0.weight[:, sl].T; dz = dz + f @ dW[:, sl].T
        a = _celu(z); da = self.dop(z, dz)
        Ls = list(net.layers)[1:] + [net.final_layer]
        for i, L in enumerate(Ls, start=1):
            Wp, dWi, dbi = getattr(self, f"{s}W{i}"), getattr(self, f"{s}dW{i}"), getattr(self, f"{s}db{i}")
            dz = F.linear(da, Wp) + F.linear(a, dWi, dbi)
            if i == len(Ls):
                return dz
            z = L(a); a, da = _celu(z), self.dop(z, dz)

    def forward(self, x):
        bl, _ = self.T.blocks(x)
        out = self.atom_diff("O", bl["O"]) + self.atom_diff("H", bl["H1"]) + self.atom_diff("H", bl["H2"])
        return out * HARTREE_EV - self.c


class NaiveDiff3D(nn.Module):
    """Same Delta, with the two networks bounded separately (joint graph P - T - c)."""
    def __init__(self, T, P):
        super().__init__(); self.T, self.P = T, P
        with torch.no_grad():
            xr = torch.tensor([X_REF], dtype=next(T.parameters()).dtype)
            self.register_buffer("c", (P(xr) - T(xr)).view(1, 1))

    def forward(self, x): return self.P(x) - self.T(x) - self.c
