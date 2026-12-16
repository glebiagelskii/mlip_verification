"""Branch-and-bound certification of MLIP properties with auto_LiRPA.

Property types (all over an axis-aligned input box):
  'lower':  f(x) >= thr  everywhere in the box   (no hole: energy above threshold)
  'upper':  f(x) <= thr  everywhere in the box   (monotone repulsion: dE/dr <= 0)

Each box ends as CERTIFIED (sound bound proves the property), FALSIFIED (a concrete
point violates it) or UNDECIDED (box smaller than min_width, budget exhausted).
"""
import time, warnings, heapq, math
import torch
warnings.filterwarnings("ignore")
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm


class Certifier:
    def __init__(self, module, dim, method="CROWN"):
        x0 = torch.zeros(1, dim) + 1.0
        self.f = module
        self.bm = BoundedModule(module, x0, verbose=False)
        self.method = method

    def bounds(self, lo, hi):
        """Sound bounds on f over a batch of boxes lo,hi: (B,dim)."""
        x = BoundedTensor((lo + hi) / 2, PerturbationLpNorm(norm=float("inf"), x_L=lo, x_U=hi))
        lb, ub = self.bm.compute_bounds(x=(x,), method=self.method)
        return lb.detach().squeeze(1), ub.detach().squeeze(1)

    def run(self, lo, hi, thr, kind="lower", min_width=1e-5, max_boxes=200000, batch=256):
        t0 = time.time()
        lo = torch.as_tensor(lo, dtype=torch.float32).view(1, -1)
        hi = torch.as_tensor(hi, dtype=torch.float32).view(1, -1)
        todo = [(lo, hi)]
        certified_vol, total_vol = 0.0, float((hi - lo).prod())
        n_eval, counterexample, undecided = 0, None, 0
        while todo:
            L = torch.cat([a for a, _ in todo[:batch]]); H = torch.cat([b for _, b in todo[:batch]])
            todo = todo[batch:]
            lb, ub = self.bounds(L, H); n_eval += len(L)
            ok = (lb >= thr) if kind == "lower" else (ub <= thr)
            certified_vol += float((H - L)[ok].prod(1).sum())
            # cheap falsification: evaluate centres of unresolved boxes
            rest = ~ok
            if rest.any():
                c = (L[rest] + H[rest]) / 2
                with torch.no_grad():
                    v = self.f(c).squeeze(1)
                bad = (v < thr) if kind == "lower" else (v > thr)
                if bad.any() and counterexample is None:
                    i = int(torch.nonzero(bad)[0]); counterexample = (c[i].tolist(), float(v[i]))
                    break
                for l, h in zip(L[rest], H[rest]):
                    w = h - l; d = int(torch.argmax(w))
                    if w[d] < min_width:
                        undecided += 1; continue
                    m = (l[d] + h[d]) / 2
                    h1 = h.clone(); h1[d] = m; l2 = l.clone(); l2[d] = m
                    todo += [(l.view(1, -1), h1.view(1, -1)), (l2.view(1, -1), h.view(1, -1))]
            if n_eval > max_boxes:
                undecided += len(todo); break
        if counterexample is not None:
            status = "FALSIFIED"
        elif undecided == 0:
            status = "CERTIFIED"
        else:
            status = "UNDECIDED"
        return dict(status=status, boxes=n_eval, time=time.time() - t0,
                    certified_frac=certified_vol / total_vol, counterexample=counterexample,
                    undecided=undecided)


def certified_lower_end(cert, a, b, thr=0.0, kind="upper", tol=1e-3, batch=32, init_width=None):
    """1-D: smallest r* in [a,b] such that the property is PROVEN on [r*, b].

    Single branch-and-bound pass. A box that is neither certified nor narrower than
    tol is split; any box lying entirely below the highest known failure is pruned
    (it cannot affect r*). Failure = a concrete violating point, or an unresolved
    box of width < tol (conservative). Returns (r_star, n_boxes, highest_violation)."""
    if init_width:
        k = max(1, int(math.ceil((b - a) / init_width))); edges = [a + (b - a) * i / k for i in range(k + 1)]
        boxes = [(edges[i], edges[i + 1]) for i in range(k)][::-1]
    else:
        boxes = [(a, b)]
    worst = a; n = 0; viol = None
    while boxes:
        boxes = [bx for bx in boxes if bx[1] > worst]
        if not boxes: break
        cur, boxes = boxes[:batch], boxes[batch:]
        L = torch.tensor([[x[0]] for x in cur]); H = torch.tensor([[x[1]] for x in cur])
        try:
            lb, ub = cert.bounds(L, H)
        except Exception:                       # e.g. overflow on a wide box: certify nothing, split
            lb = torch.full((len(cur),), -float("inf")); ub = torch.full((len(cur),), float("inf"))
        n += len(cur)
        fin = torch.isfinite(lb) & torch.isfinite(ub)
        ok = ((lb >= thr) if kind == "lower" else (ub <= thr)) & fin
        with torch.no_grad():
            v = cert.f((L + H) / 2).squeeze(1)
        bad = (v < thr) if kind == "lower" else (v > thr)
        for (lo, hi), o, bd, c in zip(cur, ok.tolist(), bad.tolist(), ((L + H) / 2).squeeze(1).tolist()):
            if o: continue
            if bd:
                if c > worst: worst, viol = c, c
                if hi - c > tol: boxes.append((c, hi))       # the part above the violation still matters
                continue
            if hi - lo < tol:
                worst = max(worst, hi); continue
            m = (lo + hi) / 2; boxes += [(lo, m), (m, hi)]
        boxes.sort(key=lambda x: -x[1])                       # refine the top first
    return worst, n, viol
