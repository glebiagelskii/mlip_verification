"""Boundable gradient graphs for the crystal toy, and the path-integral bound on energy differences.

Why: near the perfect lattice E(u) - E(0) is second order in the displacement u. A linear relaxation of
the energy graph pays first-order slack in every intermediate quantity (descriptors vary by ~1 normalised
unit over a 0.02 A box), and the network's large, mutually cancelling weights turn that slack into
~0.1-1 eV of looseness. The gradient g(u) = dDelta/du is first order in u, so the same slack is relatively
second order. Integrating along the ray t*u (Delta(0) = 0 by construction):

  Delta(u) = int_0^1 g(t u) . u dt
  |Delta(u)| <= delta * sum_i int_0^1 sup_{v in tB} |g_i(v)| dt
             <= delta * sum_i sum_k (t_k - t_{k-1}) G_i(t_k),   G_i(t) = sup_{v in tB} |g_i(v)|,

which is sound because the boxes tB are nested (B = [-delta, delta]^n). G_i(t_k) comes from CROWN on the
gradient graph over t_k B.

Gradients are forward-mode tangents with a trailing axis of size D = 3*nd (one per input coordinate).
Guards are the same exact identities as crystal.py, so values and tangents equal the true ones on the domain
(the SW cutoff tangent is f1 * sigma/t^2 * dt, which is exactly 0 in float32 where the guard is active).
"""
import math, torch, torch.nn as nn, torch.nn.functional as F
from crystal import R0, RCUT_SW, EPS, SIG, AA, BB, LAM, GAM


class GradEnv(nn.Module):
    def __init__(self, nd):
        super().__init__(); self.nd = nd; D = 3 * nd
        self.register_buffer("R0", R0.clone())
        dv = torch.zeros(1, R0.shape[0], 3, D)
        for j in range(nd):
            for k in range(3): dv[0, j, k, 3 * j + k] = 1.0
        self.register_buffer("dv", dv)

    def geom(self, u, n):
        """First n neighbour vectors v (B,n,3), distances r (B,n), tangents dv (1,n,3,D), dr (B,n,D)."""
        B = u.shape[0]; m = min(n, self.nd)
        if m: v = torch.cat([self.R0[:m] + u.view(B, self.nd, 3)[:, :m], self.R0[m:n].expand(B, -1, -1)], 1)
        else: v = self.R0[:n].expand(B, -1, -1)
        s = (v * v).sum(-1)
        r = torch.sqrt(torch.relu(s - 1.0) + 1.0)
        dv = self.dv[:, :n]
        dr = (v.unsqueeze(-1) * dv).sum(2) / r.unsqueeze(-1)            # (B,n,D)
        return v, r, dv, dr


class SWGrad(GradEnv):
    def forward(self, u): return self.from_geom(*self.geom(u, 16))

    def from_geom(self, v, r, dv, dr):
        v, r, dv, dr = v[:, :16], r[:, :16], dv[:, :16], dr[:, :16]
        tt = torch.relu(RCUT_SW - r - 1e-3) + 1e-3; it = 1.0 / tt
        f1 = torch.exp(-SIG * it)
        inv = SIG / r; q = (inv * inv) * (inv * inv)
        dq = (-4.0 / SIG) * (q * inv).unsqueeze(-1) * dr
        df1 = -(SIG * f1 * it * it).unsqueeze(-1) * dr
        g2 = 0.5 * AA * EPS * (BB * dq * f1.unsqueeze(-1) + (BB * q - 1.0).unsqueeze(-1) * df1)
        g = g2.sum(1)                                                       # (B,D)
        jj, kk = torch.triu_indices(16, 16, 1)
        vj, vk, rj, rk = v[:, jj], v[:, kk], r[:, jj], r[:, kk]
        dvj, dvk, drj, drk = dv[:, jj], dv[:, kk], dr[:, jj], dr[:, kk]
        den = rj * rk; c = (vj * vk).sum(-1) / den
        dn = (vj.unsqueeze(-1) * dvk + vk.unsqueeze(-1) * dvj).sum(2)
        dden = rj.unsqueeze(-1) * drk + rk.unsqueeze(-1) * drj
        dc = (dn - c.unsqueeze(-1) * dden) / den.unsqueeze(-1)
        itj = 1.0 / (torch.relu(RCUT_SW - rj - 1e-3) + 1e-3); itk = 1.0 / (torch.relu(RCUT_SW - rk - 1e-3) + 1e-3)
        hj, hk = torch.exp(-GAM * SIG * itj), torch.exp(-GAM * SIG * itk)
        dhj = -(GAM * SIG * hj * itj * itj).unsqueeze(-1) * drj
        dhk = -(GAM * SIG * hk * itk * itk).unsqueeze(-1) * drk
        a = c + 1.0 / 3.0
        g3 = LAM * EPS * ((2.0 * a * hj * hk).unsqueeze(-1) * dc + (a * a * hk).unsqueeze(-1) * dhj + (a * a * hj).unsqueeze(-1) * dhk)
        return g + g3.sum(1)


class BPGrad(GradEnv):
    def __init__(self, model):
        super().__init__(model.nd)
        self.m = model
        jj, kk = torch.triu_indices(4, 4, 1); self.register_buffer("jj", jj); self.register_buffer("kk", kk)

    def forward(self, u): return self.head(*self.feats(*self.geom(u, R0.shape[0])))

    def feats(self, v, r, dv, dr):
        m = self.m
        fc5 = 0.5 * torch.cos(math.pi * r / 5.0) + 0.5
        dfc5 = (-0.5 * math.pi / 5.0) * torch.sin(math.pi * r / 5.0)
        x = r.unsqueeze(-1) - m.mu                                          # (B,28,8)
        e = torch.exp(-4.0 * x * x)
        rad = (e * fc5.unsqueeze(-1)).sum(1)
        coef = e * (dfc5.unsqueeze(-1) - 8.0 * x * fc5.unsqueeze(-1))        # d/dr of each term
        drad = (coef.unsqueeze(-1) * dr.unsqueeze(2)).sum(1)                # (B,8,D)
        v4, r4, dv4, dr4 = v[:, :4], r[:, :4], dv[:, :4], dr[:, :4]
        fc3 = 0.5 * torch.cos(math.pi * r4 / 3.0) + 0.5
        dfc3 = ((-0.5 * math.pi / 3.0) * torch.sin(math.pi * r4 / 3.0)).unsqueeze(-1) * dr4
        jj, kk = self.jj, self.kk
        vj, vk, rj, rk = v4[:, jj], v4[:, kk], r4[:, jj], r4[:, kk]
        den = rj * rk; c = (vj * vk).sum(-1) / den
        dn = (vj.unsqueeze(-1) * dv4[:, kk] + vk.unsqueeze(-1) * dv4[:, jj]).sum(2)
        dden = rj.unsqueeze(-1) * dr4[:, kk] + rk.unsqueeze(-1) * dr4[:, jj]
        dc = (dn - c.unsqueeze(-1) * dden) / den.unsqueeze(-1)
        w = fc3[:, jj] * fc3[:, kk]
        dw = fc3[:, jj].unsqueeze(-1) * dfc3[:, kk] + fc3[:, kk].unsqueeze(-1) * dfc3[:, jj]
        ang, dang = [], []
        for lam, zeta in m.LZ:
            b = 1.0 + lam * c; db = lam * dc
            if zeta == 1: p, dp = b, db
            elif zeta == 2: p, dp = b * b, (2.0 * b).unsqueeze(-1) * db
            else:
                b2 = b * b; p = b2 * b2; dp = (4.0 * b2 * b).unsqueeze(-1) * db
            s = 2.0 ** (1 - zeta)
            ang.append((s * p * w).sum(1, keepdim=True))
            dang.append((s * (dp * w.unsqueeze(-1) + p.unsqueeze(-1) * dw)).sum(1, keepdim=True))
        f = torch.cat([rad] + ang, 1)                                       # (B,14)
        df = torch.cat([drad] + dang, 1)                                    # (B,14,D)
        return f, df

    def head(self, f, df):
        m = self.m
        h = (f - m.fmu) / m.fsd
        dh = (df / m.fsd.unsqueeze(-1)).transpose(1, 2)                     # (B,D,14)
        L1, L2, L3 = m.net[0], m.net[2], m.net[4]
        a1 = torch.tanh(L1(h)); da1 = (1.0 - a1 * a1).unsqueeze(1) * F.linear(dh, L1.weight)
        a2 = torch.tanh(L2(a1)); da2 = (1.0 - a2 * a2).unsqueeze(1) * F.linear(da1, L2.weight)
        return F.linear(da2, L3.weight).squeeze(-1)                         # (B,D)


def grad_module(model):
    from crystal import SW
    return SWGrad(model.nd) if isinstance(model, SW) else BPGrad(model)


class GradDelta(nn.Module):
    def __init__(self, A, B):
        super().__init__(); self.A, self.B = grad_module(A), grad_module(B)

    def forward(self, u): return self.A(u) - self.B(u)


class SharedGradDelta(nn.Module):
    """Same function as GradDelta, but geometry (and, for two networks, the descriptors) computed once and
    fed to both models. CROWN then combines the two models' linear coefficients on each shared node before
    relaxing it, so the slack of shared nonlinearities scales with the coefficient difference, not the sum."""
    def __init__(self, A, B):
        super().__init__(); self.A, self.B = grad_module(A), grad_module(B)
        self.env = self.A if isinstance(self.A, BPGrad) else self.B

    def forward(self, u):
        geo = self.env.geom(u, R0.shape[0])
        bpA, bpB = isinstance(self.A, BPGrad), isinstance(self.B, BPGrad)
        if bpA and bpB:
            f, df = self.A.feats(*geo)
            return self.A.head(f, df) - self.B.head(f, df)
        ga = self.A.head(*self.A.feats(*geo)) if bpA else self.A.from_geom(*geo)
        gb = self.B.head(*self.B.feats(*geo)) if bpB else self.B.from_geom(*geo)
        return ga - gb


def path_bound(cert, delta, dim, K=8, power=1.0):
    """eps >= sup_B |Delta| via nested boxes t_k B, t_k = (k/K)^power. Returns eps and per-step G sums."""
    ts = [(k / K) ** power for k in range(K + 1)]
    eps, rows = 0.0, []
    for k in range(1, K + 1):
        t = ts[k]
        lb, ub = cert.bounds(torch.full((1, dim), -t * delta), torch.full((1, dim), t * delta))
        G = torch.maximum(ub.abs(), lb.abs()).view(-1)
        eps += delta * (ts[k] - ts[k - 1]) * float(G.sum()); rows.append(float(G.sum()))
    return eps, rows
