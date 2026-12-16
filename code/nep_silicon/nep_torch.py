"""Explicit, boundable NEP (single element, 3-body: radial + angular l = 1..L_max) in PyTorch.

Follows GPUMD's NEP definitions (src/utilities/nep_utilities.cuh):
  fc(r)   = 0.5 cos(pi r / rc) + 0.5                      (r < rc)
  f_k(r)  = 0.5 (T_k(x) + 1) fc(r),  x = 2 (r/rc - 1)^2 - 1, T_k Chebyshev
  g_n(r)  = sum_k c[n, k] f_k(r)
  radial  q_n    = sum_j g_n(r_ij)
  angular q_{nl} = (2l+1)/(4 pi) sum_{j,k} gA_n(r_ij) gA_n(r_ik) P_l(cos theta_jik)
                   (equal to GPUMD's sum_m C3B |s_nlm|^2; checked against NEP_CPU)
  E_i = sum_h w1[h] tanh(sum_d W0[h, d] q_scaler[d] q_d - b0[h]) - b_global
"""
import math
import torch, torch.nn as nn


def read_nep(path):
    tok = open(path).read().split()
    fields, blocks, i = {}, {}, 0
    lines = [l.split("#")[0].split() for l in open(path)]
    head = {}
    vals_mode = None
    for ln in lines:
        if not ln: continue
        if ln[0] == "@":
            vals_mode = (ln[1], int(ln[2])); blocks[ln[1]] = []; continue
        if vals_mode and len(blocks[vals_mode[0]]) < vals_mode[1]:
            blocks[vals_mode[0]] += [float(v) for v in ln]; continue
        head[ln[0]] = ln[1:]
    return head, {k: torch.tensor(v, dtype=torch.float64) for k, v in blocks.items()}


def legendre(l, c):
    if l == 1: return c
    if l == 2: return 1.5 * c * c - 0.5
    if l == 3: return 2.5 * c * c * c - 1.5 * c
    if l == 4: c2 = c * c; return (35.0 * c2 * c2 - 30.0 * c2 + 3.0) / 8.0
    raise ValueError(l)


class NEP1(nn.Module):
    """Single-element 3-body NEP. forward(rv) with rv: (B, M, 3) neighbour vectors -> site energy (B, 1)."""
    def __init__(self, path):
        super().__init__()
        head, blk = read_nep(path)
        assert int(head["nep"][0]) == 1, "single element only"
        self.rcR, self.rcA = float(head["cutoff"][0]), float(head["cutoff"][1])
        self.nr, self.na = int(head["n_max"][0]), int(head["n_max"][1])
        self.br, self.ba = int(head["basis_size"][0]), int(head["basis_size"][1])
        lm = [int(x) for x in head["l_max"]]
        assert all(x == 0 for x in lm[1:]), "3-body only"
        self.L = lm[0]; self.H = int(head["ann"][0])
        self.zbl = "zbl" in head
        self.D = (self.nr + 1) + (self.na + 1) * self.L
        p = blk["parameters"]; H, D = self.H, self.D; o = 0
        W0 = p[o:o + H * D].view(H, D); o += H * D
        b0 = p[o:o + H]; o += H
        w1 = p[o:o + H]; o += H
        bg = p[o]; o += 1
        cR = p[o:o + (self.nr + 1) * (self.br + 1)].view(self.nr + 1, self.br + 1); o += cR.numel()
        cA = p[o:o + (self.na + 1) * (self.ba + 1)].view(self.na + 1, self.ba + 1); o += cA.numel()
        assert o == p.numel(), (o, p.numel())
        qs = blk["q_scaler"]
        self.lin0 = nn.Linear(D, H); self.lin1 = nn.Linear(H, 1)
        with torch.no_grad():
            self.lin0.weight.copy_(W0 * qs.view(1, -1)); self.lin0.bias.copy_(-b0)
            self.lin1.weight.copy_(w1.view(1, -1)); self.lin1.bias.fill_(-float(bg))
        self.register_buffer("cR", cR); self.register_buffer("cA", cA)
        eref = float(head["energy_reference"][0]) if "energy_reference" in head else 0.0
        self.eref = eref
        for q in self.parameters(): q.requires_grad_(False)

    def basis(self, r, rc, nb):
        """f_k(r), k = 0..nb, r: (..., ) -> (..., nb+1). Caller guarantees r < rc."""
        fc = 0.5 * torch.cos(r * (math.pi / rc)) + 0.5
        u = r * (1.0 / rc) - 1.0
        x = 2.0 * u * u - 1.0
        T = [torch.ones_like(x), x]
        for k in range(2, nb + 1): T.append(2.0 * x * T[-1] - T[-2])
        return torch.stack([0.5 * (t + 1.0) * fc for t in T[:nb + 1]], -1)

    def descriptors(self, rv):
        r = torch.sqrt((rv * rv).sum(-1))                                   # (B, M)
        gR = self.basis(r, self.rcR, self.br) @ self.cR.T                   # (B, M, nr+1)
        qR = gR.sum(1)
        gA = self.basis(r, self.rcA, self.ba) @ self.cA.T                   # (B, M, na+1)
        u = rv / r.unsqueeze(-1)
        cos = u @ u.transpose(1, 2)                                         # (B, M, M)
        qA = []
        for l in range(1, self.L + 1):
            P = legendre(l, cos) * ((2 * l + 1) / (4 * math.pi))
            qA.append(torch.einsum("bjn,bjk,bkn->bn", gA, P, gA))
        return torch.cat([qR] + qA, 1)

    def forward(self, rv):
        q = self.descriptors(rv)
        return self.lin1(torch.tanh(self.lin0(q))) + self.eref


class NEPSite(nn.Module):
    """Site energy of the central atom of a perfect-crystal environment R0 (M, 3) with the first nd
    neighbours displaced by u (B, 3 nd). Pairs among fixed neighbours are precomputed (exact).
    With ref=True returns E(u) - E(0) (relative to the undisplaced lattice)."""
    def __init__(self, nep: NEP1, R0, nd, ref=True, net=None):
        super().__init__()
        self.nep = nep; self.nd = nd
        R0 = torch.as_tensor(R0, dtype=torch.float64)
        self.register_buffer("Rd0", R0[:nd].clone()); Rf = R0[nd:]
        self.register_buffer("Rf", Rf.clone())
        with torch.no_grad():
            rf = Rf.norm(dim=-1)
            gRf = nep.basis(rf, nep.rcR, nep.br) @ nep.cR.T
            gAf = nep.basis(rf, nep.rcA, nep.ba) @ nep.cA.T
            uf = Rf / rf[:, None]; cf = uf @ uf.T
            qA_ff = [torch.einsum("jn,jk,kn->n", gAf, legendre(l, cf) * ((2 * l + 1) / (4 * math.pi)), gAf)
                     for l in range(1, nep.L + 1)]
        self.register_buffer("qR_f", gRf.sum(0)); self.register_buffer("qA_ff", torch.stack(qA_ff))
        self.register_buffer("gAf", gAf); self.register_buffer("uf", uf)
        self.net = nn.ModuleList(list(net)) if net is not None else None   # optional (lin0, lin1), e.g. a fine-tuned copy
        self.ref = ref
        if ref:
            with torch.no_grad(): self.register_buffer("e0", self.energy(torch.zeros(1, 3 * nd)))

    def descriptors(self, u):
        nep = self.nep; B = u.shape[0]
        v = self.Rd0.unsqueeze(0) + u.view(B, self.nd, 3)                  # (B, nd, 3)
        r = torch.sqrt((v * v).sum(-1))                                     # (B, nd); true r >= 2 A here
        gR = nep.basis(r, nep.rcR, nep.br) @ nep.cR.T                      # (B, nd, nr+1)
        gA = nep.basis(r, nep.rcA, nep.ba) @ nep.cA.T                      # (B, nd, na+1)
        u_d = v / r.unsqueeze(-1)
        c_df = u_d @ self.uf.T                                              # (B, nd, F)
        c_dd = u_d @ u_d.transpose(1, 2)                                    # (B, nd, nd)
        qR = self.qR_f.unsqueeze(0) + gR.sum(1)
        qA = []
        for i, l in enumerate(range(1, nep.L + 1)):
            k = (2 * l + 1) / (4 * math.pi)
            P_df = legendre(l, c_df) * k; P_dd = legendre(l, c_dd) * k
            cross = (P_df @ self.gAf)                                       # (B, nd, na+1): sum_f P_df gA_f
            t_df = 2.0 * (gA * cross).sum(1)
            t_dd = (gA.unsqueeze(2) * P_dd.unsqueeze(-1) * gA.unsqueeze(1)).sum((1, 2))
            qA.append(self.qA_ff[i].unsqueeze(0) + t_df + t_dd)
        return torch.cat([qR] + qA, 1)

    def energy(self, u):
        q = self.descriptors(u)
        lin0, lin1 = self.net if self.net is not None else (self.nep.lin0, self.nep.lin1)
        return lin1(torch.tanh(lin0(q)))

    def forward(self, u):
        e = self.energy(u)
        return e - self.e0 if self.ref else e
