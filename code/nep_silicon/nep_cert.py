"""Certificate helpers for the silicon NEP patch experiment.

PathDeriv: dE/dr of the central atom's site energy when neighbour 0 sits at distance r along its bond
           (unit vector rhat) and, optionally, neighbour 1 is displaced by t along a fixed direction
           perpendicular to its own bond. Input x = (r,) or (r, t). Written out explicitly
           (forward-mode derivative of the descriptors), so auto_LiRPA can bound it.
export_nep: write a patched network into a GPUMD nep.txt (descriptor coefficients unchanged).
"""
import math, re
import torch, torch.nn as nn
from nep_torch import legendre


def basis_d(r, rc, nb):
    """f_k(r) and df_k/dr for k = 0..nb (r < rc)."""
    a = math.pi / rc
    fc = 0.5 * torch.cos(r * a) + 0.5
    fcp = -0.5 * a * torch.sin(r * a)
    u = r * (1.0 / rc) - 1.0
    x = 2.0 * u * u - 1.0
    dx = 4.0 * u / rc
    T = [torch.ones_like(x), x]; dT = [torch.zeros_like(x), torch.ones_like(x)]
    for k in range(2, nb + 1):
        T.append(2.0 * x * T[-1] - T[-2]); dT.append(2.0 * T[-2] + 2.0 * x * dT[-1] - dT[-2])
    f = torch.stack([0.5 * (t + 1.0) * fc for t in T[:nb + 1]], -1)
    fp = torch.stack([0.5 * dt * dx * fc + 0.5 * (t + 1.0) * fcp for t, dt in zip(T[:nb + 1], dT[:nb + 1])], -1)
    return f, fp


class PathDeriv(nn.Module):
    def __init__(self, nep, R0, lin=None, transverse=False):
        super().__init__()
        self.nep = nep; self.transverse = transverse
        self.lin = nn.ModuleList(list(lin)) if lin is not None else nn.ModuleList([nep.lin0, nep.lin1])
        R0 = torch.as_tensor(R0, dtype=torch.float64)
        self.register_buffer("rhat", R0[0] / R0[0].norm())
        k = torch.tensor([(2 * l + 1) / (4 * math.pi) for l in range(1, nep.L + 1)])
        self.register_buffer("kl", k)
        mv = 2 if transverse else 1                  # neighbours that move: 0 (and 1)
        Rf = R0[mv:]
        with torch.no_grad():
            rf = Rf.norm(dim=-1); uf = Rf / rf[:, None]
            gRf = nep.basis(rf, nep.rcR, nep.br) @ nep.cR.T
            gAf = nep.basis(rf, nep.rcA, nep.ba) @ nep.cA.T
            cff = uf @ uf.T
            AFF = torch.stack([torch.einsum("jn,jk,kn->n", gAf, legendre(l, cff), gAf) for l in range(1, nep.L + 1)])
            c0f = uf @ self.rhat
            S0F = torch.stack([(legendre(l, c0f)[:, None] * gAf).sum(0) for l in range(1, nep.L + 1)])  # (L, na+1)
        self.register_buffer("qRf", gRf.sum(0)); self.register_buffer("AFF", AFF); self.register_buffer("S0F", S0F)
        self.register_buffer("gAf", gAf); self.register_buffer("uf", uf)
        if transverse:
            R1 = R0[1]; e = torch.linalg.cross(R1, R0[0]); e = e / e.norm()
            self.register_buffer("R1", R1.clone()); self.register_buffer("e1", e)

    def forward(self, x):
        nep = self.nep; L = nep.L
        r = x[:, 0]
        fR, fRp = basis_d(r, nep.rcR, nep.br); fA, fAp = basis_d(r, nep.rcA, nep.ba)
        gR0, gR0p = fR @ nep.cR.T, fRp @ nep.cR.T            # (B, nr+1)
        gA0, gA0p = fA @ nep.cA.T, fAp @ nep.cA.T            # (B, na+1)
        qR = self.qRf.unsqueeze(0) + gR0
        qA, dqA = [], []
        if self.transverse:
            v1 = self.R1.unsqueeze(0) + x[:, 1:2] * self.e1.unsqueeze(0)          # (B, 3)
            r1 = torch.sqrt((v1 * v1).sum(-1, keepdim=True)); u1 = v1 / r1
            gR1 = nep.basis(r1, nep.rcR, nep.br).squeeze(1) @ nep.cR.T
            gA1 = nep.basis(r1, nep.rcA, nep.ba).squeeze(1) @ nep.cA.T
            qR = qR + gR1
            c1f = u1 @ self.uf.T                                                  # (B, F)
            c01 = (u1 * self.rhat.unsqueeze(0)).sum(-1, keepdim=True)            # (B, 1)
        for i, l in enumerate(range(1, L + 1)):
            k = float(self.kl[i])
            s0 = self.S0F[i].unsqueeze(0)                                         # sum_f P(c0f) gA_f
            q = self.AFF[i].unsqueeze(0) + 2.0 * gA0 * s0 + gA0 * gA0
            dq = 2.0 * gA0p * s0 + 2.0 * gA0 * gA0p
            if self.transverse:
                P01 = legendre(l, c01)
                q = q + 2.0 * (legendre(l, c1f) @ self.gAf) * gA1 + gA1 * gA1 + 2.0 * P01 * gA0 * gA1
                dq = dq + 2.0 * P01 * gA0p * gA1
            qA.append(k * q); dqA.append(k * dq)
        q = torch.cat([qR] + qA, 1); dq = torch.cat([gR0p] + dqA, 1)
        l0, l1 = self.lin
        h = torch.tanh(l0(q))
        dz = dq @ l0.weight.T
        return ((1.0 - h * h) * dz) @ l1.weight.T


def export_nep(src_path, dst_path, nep, l0, l1, qs):
    """Copy src nep.txt, replacing the ANN parameters by (l0, l1). qs: q_scaler (D,)."""
    H, D = l0.weight.shape
    W0 = (l0.weight / qs.view(1, -1)).reshape(-1); b0 = -l0.bias; w1 = l1.weight.reshape(-1); bg = -l1.bias.reshape(-1)
    ann = torch.cat([W0, b0, w1, bg]).tolist()
    lines = open(src_path).read().split("\n")
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("@ parameters"):
            n = int(ln.split()[2]); out.append(ln); vals = []
            j = i + 1
            while len(vals) < n:
                vals += lines[j].split(); j += 1
            vals = [f"{v:.9e}" for v in ann] + vals[len(ann):]
            out += vals; i = j; continue
        out.append(ln); i += 1
    open(dst_path, "w").write("\n".join(out))
