"""Certified equivalence over the *whole* internal configuration space of one water molecule.

Input x = (r1, r2, theta): both O-H lengths and the H-O-H angle (3-D). Teacher = ANI-2x's
8-member ensemble mean, student = one member (8x cheaper). Certified: |Delta(x)| <= eps on
a box of geometries, with

    Delta(x) = [E_T(x) - E_T(x0)] - [E_S(x) - E_S(x0)],   x0 = equilibrium geometry.

Because the box is the molecule's full internal configuration space (in that range), the bound
gives |F_T - F_S| <= eps for the molecule's internal (classical or path-integral) free energy,
restricted to the box.
"""
import math, os, sys, json, time, heapq, warnings
os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1"); warnings.filterwarnings("ignore")
import numpy as np, torch, torch.nn as nn
from ani_dimer import ani2x, HARTREE_EV


def celu(x):
    return torch.relu(x) + 0.1 * (torch.exp(-torch.relu(torch.relu(-x) / 0.1)) - 1.0)


class Monomer(nn.Module):
    """ANI-2x energy (eV) of H2O at (r1, r2, theta), averaged over the chosen ensemble members."""

    def __init__(self, model, members):
        super().__init__()
        nnp = model.potentials.nnp; R, A = nnp.aev_computer.radial, nnp.aev_computer.angular
        self.syms = list(model.symbols)
        self.etaR, self.rcR = float(R.eta), float(R.cutoff)
        self.etaA, self.rcA, self.zeta = float(A.eta), float(A.cutoff), float(A.zeta)
        self.register_buffer("shR", R.shifts.detach().clone().view(1, -1))
        self.register_buffer("shA", A.shifts.detach().clone().view(1, -1))
        self.register_buffer("sec", A.sections.detach().clone().view(1, -1))
        ns = len(self.syms)
        triu = torch.zeros(ns, ns, dtype=torch.long); i1, i2 = torch.triu_indices(ns, ns)
        triu[i1, i2] = torch.arange(len(i1)); triu[i2, i1] = torch.arange(len(i1)); self.triu = triu
        allm = nnp.neural_networks.members
        self.members = nn.ModuleList([nn.ModuleDict({k: allm[i].atomics[k] for k in ("H", "O")}) for i in members])
        for p in self.parameters(): p.requires_grad_(False)

    def fc(self, r, rc):
        return 0.5 * torch.cos(r * (math.pi / rc)) + 0.5

    def radial(self, r):
        x = r - self.shR
        return 0.25 * torch.exp(-self.etaR * torch.relu(x * x)) * self.fc(r, self.rcR)

    def angular(self, rij, rik, c):
        s = torch.sqrt(torch.relu(1.0 - 0.9025 * c * c - 0.09) + 0.09)          # true >= 0.0975
        cd = 0.95 * c * torch.cos(self.sec) + s * torch.sin(self.sec)
        base = torch.relu(0.5 * (1.0 + cd) - 0.1) + 0.1                         # true >= 0.122
        ang = 2.0 * torch.exp(self.zeta * torch.log(base))                       # (B,4)
        y = 0.5 * (rij + rik) - self.shA
        rad = torch.exp(-self.etaA * torch.relu(y * y)) * self.fc(rij, self.rcA) * self.fc(rik, self.rcA)
        return (rad.unsqueeze(2) * ang.unsqueeze(1)).reshape(-1, 4 * self.shA.shape[1])

    @staticmethod
    def run(net, blocks):
        L0 = net.layers[0]; z = L0.bias
        for start, f in blocks:
            z = z + f @ L0.weight[:, start:start + f.shape[1]].T
        h = celu(z)
        for L in list(net.layers)[1:]: h = celu(L(h))
        return net.final_layer(h)

    def forward(self, x):
        r1, r2, th = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        c0 = torch.cos(th)
        r12 = torch.sqrt(torch.relu(r1 * r1 + r2 * r2 - 2.0 * r1 * r2 * c0 - 1.0) + 1.0)   # true r12 >= 1.28 A
        c1 = (r1 * r1 + r12 * r12 - r2 * r2) / (2.0 * r1 * r12)
        c2 = (r2 * r2 + r12 * r12 - r1 * r1) / (2.0 * r2 * r12)
        H, O = self.syms.index("H"), self.syms.index("O")
        R = lambda s: s * 16
        A = lambda a, b: len(self.syms) * 16 + int(self.triu[a, b]) * 32
        g1, g2, g12 = self.radial(r1), self.radial(r2), self.radial(r12)
        blocks = {"O": [(R(H), g1 + g2), (A(H, H), self.angular(r1, r2, c0))],
                  "H1": [(R(O), g1), (R(H), g12), (A(H, O), self.angular(r1, r12, c1))],
                  "H2": [(R(O), g2), (R(H), g12), (A(H, O), self.angular(r2, r12, c2))]}
        sp = {"O": "O", "H1": "H", "H2": "H"}
        E = 0.0
        for m in self.members:
            for a, bl in blocks.items(): E = E + self.run(m[sp[a]], bl)
        return E / len(self.members) * HARTREE_EV


class Delta(nn.Module):
    def __init__(self, T, S, x0):
        super().__init__(); self.T, self.S = T, S
        with torch.no_grad(): self.register_buffer("c", (T(x0) - S(x0)).view(1, 1))
    def forward(self, x): return self.T(x) - self.S(x) - self.c


def bab_eps(cert, f, lo, hi, scale, rel_slack=0.10, abs_slack=2e-3, batch=64, max_boxes=40000, min_rel=1e-3):
    """Best-first branch-and-bound for max|f| over an n-D box; returns a sound eps at any stage."""
    import itertools
    tie = itertools.count()                          # unique tie-breaker so heap never compares tensors
    heap, seen, n = [], 0.0, 0
    todo = [(lo.clone(), hi.clone())]
    t0 = time.time()
    while True:
        for i in range(0, len(todo), batch):
            cur = todo[i:i + batch]
            L = torch.stack([a for a, _ in cur]); H = torch.stack([b for _, b in cur])
            try:
                lb, ub = cert.bounds(L, H); bnd = torch.maximum(ub, -lb)
                bnd = torch.where(torch.isfinite(bnd), bnd, torch.full_like(bnd, float("inf")))
            except Exception:
                bnd = torch.full((len(cur),), float("inf"))
            with torch.no_grad():
                seen = max(seen, float(f((L + H) / 2).abs().max()))
            n += len(cur)
            for (a, b), bb in zip(cur, bnd.tolist()):
                heapq.heappush(heap, (-bb, next(tie), a, b))
        todo = []; target = max(seen * (1 + rel_slack), seen + abs_slack)
        while heap and -heap[0][0] > target and len(todo) < batch * 4:
            nb, k, a, b = heapq.heappop(heap)
            w = (b - a) / scale; d = int(torch.argmax(w))
            if w[d] < min_rel:
                heapq.heappush(heap, (nb, k, a, b)); break
            m = (a[d] + b[d]) / 2; b1 = b.clone(); b1[d] = m; a2 = a.clone(); a2[d] = m
            todo += [(a, b1), (a2, b)]
        if not todo or n > max_boxes: break
    return dict(eps_cert=-heap[0][0], eps_seen=seen, boxes=n, seconds=round(time.time() - t0, 1),
                loosest_box=[heap[0][2].tolist(), heap[0][3].tolist()])


def torchani_monomer(model, x):
    Z = {s: int(z) for s, z in zip(model.symbols, model.atomic_numbers)}
    n = len(x); c = torch.zeros(n, 3, 3)
    c[:, 1, 0] = x[:, 0]; c[:, 2, 0] = x[:, 1] * torch.cos(x[:, 2]); c[:, 2, 1] = x[:, 1] * torch.sin(x[:, 2])
    sp = torch.tensor([[Z["O"], Z["H"], Z["H"]]]).repeat(n, 1)
    with torch.no_grad():
        return (model((sp, c)).energies * HARTREE_EV).view(-1, 1)
