"""TanhDiff with a second relaxation that stays tight when the edit shifts pre-activations a lot.

g(z, d) = tanh(z + d) - tanh(z), z in [zl, zu], d in [dl, du].

Lemma 1 (diffverify.TanhDiff): linear in d only, slack ~ |d| (s_u - s_l). When d is large but nearly
constant over the box, s_u - s_l does not shrink with the box, so neither does the slack.

Taylor relaxation (new): expand g at the box centre (z0, d0),
  g(z, d) = g0 + a (z - z0) + b (d - d0) + r,   a = t'(z0 + d0) - t'(z0),  b = t'(z0 + d0),
  |r| <= 1/2 [ |H_zz| hz^2 + 2 |H_zd| hz hd + |H_dd| hd^2 ],
with H_zz = t''(z+d) - t''(z), H_zd = H_dd = t''(z+d), |t''| bounded on the intervals involved
(hz, hd half-widths). Its slack is quadratic in the box widths, whatever the size of d.

Per neuron, the relaxation with the smaller slack at the box (max gap between the upper and lower
lines over the box) is used. Both are sound, so the choice is sound.
"""
import torch
from auto_LiRPA import register_custom_op
from auto_LiRPA.operators import Bound
from diffverify import tanhdiff_relax

C2 = 4.0 / (3.0 * 3.0 ** 0.5)          # max |tanh''|


def _t1(x): return 1.0 - torch.tanh(x) ** 2
def _t2(x): t = torch.tanh(x); return -2.0 * t * (1.0 - t * t)


def _max_abs_t2(lo, hi):
    """max |tanh''| on [lo, hi]: attained at an endpoint or at +-0.6585 (the extrema of tanh'')."""
    xs = 0.6584789484624084
    m = torch.maximum(_t2(lo).abs(), _t2(hi).abs())
    for x in (xs, -xs):
        inside = (lo <= x) & (hi >= x)
        m = torch.where(inside, torch.full_like(m, C2), m)
    return m


def taylor_relax(zl, zu, dl, du):
    z0, d0 = (zl + zu) / 2, (dl + du) / 2; hz, hd = (zu - zl) / 2, (du - dl) / 2
    a = _t1(z0 + d0) - _t1(z0); b = _t1(z0 + d0); g0 = torch.tanh(z0 + d0) - torch.tanh(z0)
    m_s = _max_abs_t2(zl + dl, zu + du); m_z = _max_abs_t2(zl, zu)
    r = 0.5 * ((m_s + m_z) * hz * hz + 2.0 * m_s * hz * hd + m_s * hd * hd)
    c = g0 - a * z0 - b * d0
    return a, b, c - r, c + r, 2.0 * r          # slopes, lower/upper intercepts, slack


class TanhDiff2Op(torch.autograd.Function):
    @staticmethod
    def symbolic(g, z, d): return g.op("custom::TanhDiff2", z, d)

    @staticmethod
    def forward(ctx, z, d):
        ctx.save_for_backward(z, d); return torch.tanh(z + d) - torch.tanh(z)

    @staticmethod
    def backward(ctx, go):
        z, d = ctx.saved_tensors
        return go * (_t1(z + d) - _t1(z)), go * _t1(z + d)


class BoundTanhDiff2(Bound):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.requires_input_bounds = [0, 1]

    def forward(self, z, d): return torch.tanh(z + d) - torch.tanh(z)

    def interval_propagate(self, *v):
        lo_hi = lambda t: (t.lower, t.upper) if hasattr(t, "lower") else (t[0], t[1])
        (zl, zu), (dl, du) = lo_hi(v[0]), lo_hi(v[1])
        # Lemma 1 interval and Taylor interval; take the intersection
        sl = torch.minimum(_t1(zl + dl.clamp(max=0)), _t1(zu + du.clamp(min=0)))
        c = torch.stack([dl * 0, du * 0])  # placeholder to keep shapes
        kL, bL, kU, bU = tanhdiff_relax(zl, zu, dl, du)
        l1 = torch.minimum(kL * dl + bL, kL * du + bL); u1 = torch.maximum(kU * dl + bU, kU * du + bU)
        a, b, cl, cu, _ = taylor_relax(zl, zu, dl, du)
        lin_min = torch.minimum(a * zl, a * zu) + torch.minimum(b * dl, b * du)
        lin_max = torch.maximum(a * zl, a * zu) + torch.maximum(b * dl, b * du)
        lo, hi = torch.maximum(l1, lin_min + cl), torch.minimum(u1, lin_max + cu)
        from auto_LiRPA.operators.base import Interval
        return Interval(lo, hi)

    def bound_backward(self, last_lA, last_uA, z, d, **kwargs):
        zl, zu, dl, du = z.lower, z.upper, d.lower, d.upper
        kL, bL, kU, bU = tanhdiff_relax(zl, zu, dl, du)           # Lemma 1: slopes in d only
        gap1 = torch.maximum((kU - kL) * dl + (bU - bL), (kU - kL) * du + (bU - bL))
        a, b, cl, cu, gap2 = taylor_relax(zl, zu, dl, du)
        use2 = gap2 < gap1
        zero = torch.zeros_like(a)
        aL = torch.where(use2, a, zero); aU = aL                 # slope in z (same for both sides)
        dL = torch.where(use2, b, kL); dU = torch.where(use2, b, kU)
        cL = torch.where(use2, cl, bL); cU = torch.where(use2, cu, bU)

        def side(A, lower):
            if A is None: return None, None, 0
            Ap, An = A.clamp(min=0), A.clamp(max=0)
            if lower: kz = Ap * aL + An * aU; kd = Ap * dL + An * dU; bias = Ap * cL + An * cU
            else: kz = Ap * aU + An * aL; kd = Ap * dU + An * dL; bias = Ap * cU + An * cL
            return kz, kd, bias.sum(dim=list(range(2, bias.ndim)))
        lz, ld, lb = side(last_lA, True); uz, ud, ub = side(last_uA, False)
        return [(lz, uz), (ld, ud)], lb, ub


register_custom_op("custom::TanhDiff2", BoundTanhDiff2)
