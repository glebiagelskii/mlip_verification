"""Certified equivalence between two MLIPs: prove |Delta(r)| <= eps on an interval, where

    Delta(r) = [E_A(r) - E_A(r0)] - [E_B(r) - E_B(r0)]

compares the models' energies *relative to a shared reference geometry* r0 (their absolute
energy zeros differ). Here A = ANI-2x, B = ANI-2xr (TorchANI's 'added repulsion' model), on
the H2O slice of ani_water_generic.py (one O-H length r, rest of the molecule fixed).

Branch-and-bound for the smallest provable eps:
  * every box carries a sound bound b_i = max(ub_i, -lb_i) on |Delta| over the box
    (auto_LiRPA CROWN-IBP on the single graph A - B - c);
  * the certified eps is max_i b_i over a partition of the interval, valid at any stage;
  * boxes are split, largest bound first, while b_i exceeds the best |Delta| seen at
    a concrete point by more than the requested slack, down to a minimum width.
So eps_cert is always sound; eps_seen (a concrete point) is a lower bound on the true max.

usage: python equivalence.py ani2xr.pt
"""
import sys, json, time, math, warnings, heapq
warnings.filterwarnings("ignore")
import torch, torch.nn as nn
import erf_bound                                     # sound bounds for erf (GELU in ANI-2xr)
from torchani.arch import simple_ani
from torchani.models import SYMBOLS_2X_ZNUM_ORDER
from ani_dimer import ani2x
from ani_water_generic import WaterGeneric
from certify import Certifier

R0 = 0.9634   # shared reference geometry: the water slice's equilibrium O-H length (A)


class Difference(nn.Module):
    def __init__(self, mA, mB, r0=R0):
        super().__init__()
        self.A, self.B = WaterGeneric(mA), WaterGeneric(mB)
        with torch.no_grad():
            x = torch.tensor([[r0]])
            c = (self.A(x) - self.B(x)).view(1, 1)
        self.register_buffer("c", c)

    def forward(self, r):
        return self.A(r) - self.B(r) - self.c


def certify_eps(cert, f, a, b, init_width=0.005, min_width=2e-5, rel_slack=0.05, abs_slack=1e-3,
                batch=64, max_boxes=60000):
    k = max(1, math.ceil((b - a) / init_width)); e = [a + (b - a) * i / k for i in range(k + 1)]
    todo = [(e[i], e[i + 1]) for i in range(k)]
    heap, seen, n = [], 0.0, 0                       # heap of (-bound, lo, hi)
    t0 = time.time()
    while True:
        for i in range(0, len(todo), batch):
            cur = todo[i:i + batch]
            L = torch.tensor([[x[0]] for x in cur]); H = torch.tensor([[x[1]] for x in cur])
            try:
                lb, ub = cert.bounds(L, H)
                bnd = torch.maximum(ub, -lb)
                bnd = torch.where(torch.isfinite(bnd), bnd, torch.full_like(bnd, float("inf")))
            except Exception:
                bnd = torch.full((len(cur),), float("inf"))
            with torch.no_grad():
                v = f((L + H) / 2).view(-1).abs()
            seen = max(seen, float(v.max())); n += len(cur)
            for (lo, hi), bb in zip(cur, bnd.tolist()):
                heapq.heappush(heap, (-bb, lo, hi))
        todo = []
        target = max(seen * (1 + rel_slack), seen + abs_slack)
        while heap and -heap[0][0] > target and len(todo) < batch * 4:
            nb, lo, hi = heapq.heappop(heap)
            if hi - lo < min_width:
                heapq.heappush(heap, (nb, lo, hi)); break      # cannot split further
            m = (lo + hi) / 2; todo += [(lo, m), (m, hi)]
        if not todo or n > max_boxes:
            break
    eps = -heap[0][0] if heap else float("nan")
    worst = heap[0][1:] if heap else None
    return dict(eps_cert=eps, eps_seen=seen, boxes=n, seconds=round(time.time() - t0, 1),
                loosest_box=worst)


if __name__ == "__main__":
    mB = simple_ani(lot="wb97x-631gd", symbols=SYMBOLS_2X_ZNUM_ORDER, ensemble_size=8, dispersion=False,
                    repulsion=True, strategy="pyaev", neighborlist="all_pairs", periodic_table_index=True)
    mB.load_state_dict(torch.load(sys.argv[1], map_location="cpu", weights_only=True)); mB.eval()
    mA = ani2x()
    D = Difference(mA, mB).eval()
    for p in D.parameters(): p.requires_grad_(False)
    cert = Certifier(D, 1, "CROWN-IBP")
    intervals = {"near-eq  [0.90, 1.03]": (0.90, 1.03),
                 "vib      [0.85, 1.10]": (0.85, 1.10),
                 "wide     [0.80, 1.20]": (0.80, 1.20),
                 "short    [0.50, 0.80]": (0.50, 0.80)}
    out = {}
    for name, (a, b) in intervals.items():
        r = torch.linspace(a, b, 4001).view(-1, 1)
        with torch.no_grad():
            dense = float(D(r).abs().max())
        res = certify_eps(cert, D, a, b)
        res["eps_dense"] = dense
        out[name] = res
        print(name, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    json.dump(out, open("equivalence.json", "w"), indent=1)
