"""Two certificates for the patched teacher.

Certificate 1 (single network): along the compressed-bond path (neighbour 0 at distance r on its bond,
everything else on its lattice site) the radial derivative dE/dr < 0 for every r in [R_A, R_B]: the
model is repulsive there. Bounded with CROWN on the forward-mode gradient graph, 1-D branch and bound.

Certificate 2 (two networks): over the thermal box {first nd neighbours, each component in [-delta, delta]}
|[P(u) - P(0)] - [T(u) - T(0)]| <= eps, with the differential graph (diffverify.DiffDelta), compared with
the naive joint graph, and with a sampled lower bound on the true maximum.
"""
import time, torch, torch.nn as nn
from crystal import BPAtom, R0
from crystal_grad import BPGrad
from crystal_patch import RHAT, RB
from certify import Certifier

R_A, R_B = 1.20, 2.00


def load(nd, which):
    ck = torch.load("/home/claude/crown_mlip/crystal_patched.pt")
    m = BPAtom(nd, 64, ck["fmu"], ck["fsd"]); m.load_state_dict(ck[which])
    for p in m.parameters(): p.requires_grad_(False)
    return m.eval()


class RadialDeriv(nn.Module):
    """s = r - r0 (1-D) -> dE/dr of the central atom's energy along the bond of neighbour 0."""
    def __init__(self, model):
        super().__init__(); self.g = BPGrad(model)
        self.register_buffer("rhat", RHAT.view(1, 3))

    def forward(self, s):
        return (self.g(s * self.rhat)[:, :3] * self.rhat).sum(1, keepdim=True)


def certify_repulsive(model, a=R_A, b=R_B, tol=1e-4, batch=256, max_iter=200):
    """Branch and bound on [a, b]: returns dict(certified, counterexample, boxes)."""
    f = RadialDeriv(model).eval(); cert = Certifier(f, 1, "CROWN")
    todo = [(a - RB, b - RB)]; done, n = 0, 0
    for _ in range(max_iter):
        if not todo: break
        cur, todo = todo[:batch], todo[batch:]
        lo = torch.tensor([[x] for x, _ in cur]); hi = torch.tensor([[y] for _, y in cur])
        _, ub = cert.bounds(lo, hi); n += len(cur)
        for (x, y), u in zip(cur, ub.view(-1).tolist()):
            if u < 0: continue
            mid = torch.tensor([[(x + y) / 2]])
            with torch.no_grad(): val = float(f(mid))
            if val >= 0: return dict(certified=False, counterexample_r=RB + (x + y) / 2, dEdr=val, boxes=n)
            if y - x < tol: return dict(certified=False, counterexample_r=None, unresolved=(RB + x, RB + y), boxes=n)
            todo += [(x, (x + y) / 2), ((x + y) / 2, y)]
    return dict(certified=not todo, boxes=n)
