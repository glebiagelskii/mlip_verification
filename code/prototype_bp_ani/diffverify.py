"""Differential bound propagation for a network and a modified copy of it (same architecture).

Instead of bounding P(h) and T(h) separately and subtracting, the graph carries the teacher's activations a_l
and the differences da_l = a_l^P - a_l^T layer by layer (ReluDiff/NeuroDiff idea, Paulsen et al. 2020), for
tanh networks:

  dz_l = W'_l da_{l-1} + dW_l a_{l-1} + db_l           (linear: exact)
  da_l = tanh(z_l + dz_l) - tanh(z_l)                    (custom op TanhDiff below)

TanhDiff(z, d) = d * tanh'(xi) for some xi between z and z + d (mean value theorem), so with z in [zl, zu],
d in [dl, du] and s = tanh' over I = [zl + min(dl, 0), zu + max(du, 0)] in [sl, su]:
  min(sl d, su d) <= TanhDiff(z, d) <= max(sl d, su d).
The upper (lower) envelope is convex (concave) piecewise linear in d, so its chord over [dl, du] is a sound
linear upper (lower) bound. Its slack is proportional to |d| (su - sl): small when the weight change is small.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from auto_LiRPA import register_custom_op
from auto_LiRPA.operators import Bound


def _sech2_range(lo, hi):
    """Range of tanh'(x) = 1 - tanh(x)^2 over [lo, hi]."""
    t = lambda x: 1.0 - torch.tanh(x) ** 2
    near = torch.where((lo <= 0) & (hi >= 0), torch.zeros_like(lo), torch.where(lo > 0, lo, hi))
    far = torch.where(lo.abs() > hi.abs(), lo, hi)
    return t(far), t(near)


def tanhdiff_relax(zl, zu, dl, du):
    """Linear bounds kL d + bL <= f <= kU d + bU."""
    sl, su = _sech2_range(zl + dl.clamp(max=0), zu + du.clamp(min=0))
    w = (du - dl).clamp(min=1e-12)
    pos, neg = dl >= 0, du <= 0
    kU = torch.where(pos, su, torch.where(neg, sl, (su * du - sl * dl) / w))
    bU = torch.where(pos | neg, torch.zeros_like(dl), su * du - kU * du)
    kL = torch.where(pos, sl, torch.where(neg, su, (sl * du - su * dl) / w))
    bL = torch.where(pos | neg, torch.zeros_like(dl), sl * du - kL * du)
    return kL, bL, kU, bU


class TanhDiffOp(torch.autograd.Function):
    @staticmethod
    def symbolic(g, z, d): return g.op("custom::TanhDiff", z, d)

    @staticmethod
    def forward(ctx, z, d): return torch.tanh(z + d) - torch.tanh(z)


class BoundTanhDiff(Bound):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.requires_input_bounds = [0, 1]

    def forward(self, z, d): return torch.tanh(z + d) - torch.tanh(z)

    def interval_propagate(self, *v):
        (zl, zu), (dl, du) = v
        sl, su = _sech2_range(zl + dl.clamp(max=0), zu + du.clamp(min=0))
        c = torch.stack([dl * sl, dl * su, du * sl, du * su])
        return c.min(0).values, c.max(0).values

    def bound_backward(self, last_lA, last_uA, z, d, **kwargs):
        kL, bL, kU, bU = tanhdiff_relax(z.lower, z.upper, d.lower, d.upper)

        def side(A, lower):
            if A is None: return None, 0
            Ap, An = A.clamp(min=0), A.clamp(max=0)
            if lower: k = Ap * kL + An * kU; b = Ap * bL + An * bU
            else: k = Ap * kU + An * kL; b = Ap * bU + An * bL
            return k, b.sum(dim=list(range(2, b.ndim)))
        lA, lb = side(last_lA, True); uA, ub = side(last_uA, False)
        return [(None, None), (lA, uA)], lb, ub


register_custom_op("custom::TanhDiff", BoundTanhDiff)


class DiffNet(nn.Module):
    """P.net(h) - T.net(h) for two networks Linear-Tanh-Linear-Tanh-Linear of the same shape."""
    def __init__(self, Tnet, Pnet):
        super().__init__()
        self.T = Tnet
        for i in (0, 2, 4):
            self.register_buffer(f"W{i}", Pnet[i].weight.detach().clone())
            self.register_buffer(f"dW{i}", (Pnet[i].weight - Tnet[i].weight).detach().clone())
            self.register_buffer(f"db{i}", (Pnet[i].bias - Tnet[i].bias).detach().clone())

    def forward(self, h):
        T = self.T
        z1 = T[0](h); dz1 = F.linear(h, self.dW0, self.db0)
        a1 = torch.tanh(z1); da1 = TanhDiffOp.apply(z1, dz1)
        z2 = T[2](a1); dz2 = F.linear(da1, self.W2) + F.linear(a1, self.dW2, self.db2)
        a2 = torch.tanh(z2); da2 = TanhDiffOp.apply(z2, dz2)
        return F.linear(da2, self.W4) + F.linear(a2, self.dW4, self.db4)


class DiffDelta(nn.Module):
    """[P(u) - P(0)] - [T(u) - T(0)] with shared descriptors and differential network graph."""
    def __init__(self, Tm, Pm):
        super().__init__(); self.Tm = Tm; self.d = DiffNet(Tm.net, Pm.net)
        z = torch.zeros(1, 3 * Tm.nd)
        with torch.no_grad(): self.register_buffer("c", (Pm(z) - Tm(z)).view(1, 1))

    def forward(self, u):
        h = (self.Tm.features(u) - self.Tm.fmu) / self.Tm.fsd
        return self.d(h) - self.c


class NaiveDelta(nn.Module):
    """Same function, shared descriptors but the two networks bounded separately."""
    def __init__(self, Tm, Pm):
        super().__init__(); self.Tm, self.Pm = Tm, Pm
        z = torch.zeros(1, 3 * Tm.nd)
        with torch.no_grad(): self.register_buffer("c", (Pm(z) - Tm(z)).view(1, 1))

    def forward(self, u):
        h = (self.Tm.features(u) - self.Tm.fmu) / self.Tm.fsd
        return self.Pm.net(h) - self.Tm.net(h) - self.c
