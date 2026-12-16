"""Certification drivers for the 3-D water patch experiment (float64 throughout).

bounds(mod)              -> function (L, H) -> sound (lb, ub) over a batch of boxes (CROWN)
eps_bab(...)             -> smallest provable eps >= sup |f| over a box (best-first branch and bound)
prove_upper(...)         -> prove f <= thr over a box, or return a concrete counterexample
lowest_certified(...)    -> smallest r_lo (on a grid) such that dE/dr1 <= 0 is proven on [r_lo, r_hi] x rest
"""
import os, sys, time, math, heapq, copy, warnings, itertools
warnings.filterwarnings("ignore")
import torch
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm

OPTS = {"activation_bound_option": "zero-lb"}   # sound; keeps the lower bound of relu(x-c)+c guards at >= c


def bounds(mod, dim=3):
    x0 = torch.zeros(1, dim) + 0.5
    bm = BoundedModule(mod, x0, verbose=False, bound_opts=OPTS)
    def f(L, H):
        xb = BoundedTensor((L + H) / 2, PerturbationLpNorm(norm=float("inf"), x_L=L, x_U=H))
        lb, ub = bm.compute_bounds(x=(xb,), method="CROWN")
        lb, ub = lb.detach().view(-1), ub.detach().view(-1)
        bad = ~(torch.isfinite(lb) & torch.isfinite(ub))
        lb[bad] = -float("inf"); ub[bad] = float("inf")
        return lb, ub
    return f


def _split(l, h, scale):
    d = int(torch.argmax((h - l) / scale)); m = (l[d] + h[d]) / 2
    h1 = h.clone(); h1[d] = m; l2 = l.clone(); l2[d] = m
    return (l, h1), (l2, h)


def eps_bab(mod, lo, hi, max_boxes=3000, batch=32, rel_slack=0.05, abs_slack=2e-4, n_split0=(1, 1, 1), log=None, seen0=0.0):
    """Best-first BaB for sup |f| over [lo, hi]. Returns dict(eps_cert, eps_seen, boxes, time)."""
    B = bounds(mod, lo.numel()); scale = (hi - lo).view(-1).clamp(min=1e-12)
    t0 = time.time(); lo, hi = lo.view(-1), hi.view(-1)
    grids = [torch.linspace(float(lo[i]), float(hi[i]), n_split0[i] + 1) for i in range(len(lo))]
    todo = []
    for idx in itertools.product(*[range(n) for n in n_split0]):
        l = torch.stack([grids[i][j] for i, j in enumerate(idx)]); h = torch.stack([grids[i][j + 1] for i, j in enumerate(idx)])
        todo.append((l, h))
    heap, seen, n = [], seen0, 0
    _tie = itertools.count()
    while True:
        for i in range(0, len(todo), batch):
            cur = todo[i:i + batch]
            L = torch.stack([a for a, _ in cur]); H = torch.stack([b for _, b in cur])
            lb, ub = B(L, H); n += len(cur)
            with torch.no_grad():
                v = mod((L + H) / 2).view(-1).abs()
            seen = max(seen, float(v.max()))
            for (l, h), b in zip(cur, torch.maximum(ub, -lb).tolist()):
                heapq.heappush(heap, (-b, next(_tie), l, h))
        top = -heap[0][0]
        if log and n % 500 < batch: print(f"  boxes {n}: eps_cert {top*1000:.2f} meV, seen {seen*1000:.2f} meV, {time.time()-t0:.0f}s", flush=True)
        if top <= seen * (1 + rel_slack) + abs_slack or n >= max_boxes:
            break
        todo = []
        while heap and len(todo) < batch and -heap[0][0] > seen * (1 + rel_slack) + abs_slack:
            _, _, l, h = heapq.heappop(heap); todo += list(_split(l, h, scale))
    leaves = [(l, h) for _, _, l, h in heap]
    return dict(eps_cert=-heap[0][0], eps_seen=seen, boxes=n, time=time.time() - t0, leaves=leaves)


def prove_upper(mod, lo, hi, thr=0.0, max_boxes=20000, batch=64, min_width=1e-6):
    """Prove f <= thr on [lo, hi]. Returns dict(status, boxes, time, counterexample)."""
    B = bounds(mod, lo.numel()); scale = (hi - lo).view(-1).clamp(min=1e-12); t0 = time.time()
    todo = [(lo.view(-1), hi.view(-1))]; n = 0
    while todo:
        cur, todo = todo[:batch], todo[batch:]
        L = torch.stack([a for a, _ in cur]); H = torch.stack([b for _, b in cur])
        lb, ub = B(L, H); n += len(cur)
        with torch.no_grad():
            v = mod((L + H) / 2).view(-1)
        if (v > thr).any():
            i = int(torch.nonzero(v > thr)[0])
            return dict(status="FALSIFIED", boxes=n, time=time.time() - t0, counterexample=((L[i] + H[i]) / 2).tolist())
        for l, h, ok in zip(L, H, (ub <= thr).tolist()):
            if ok: continue
            if float((h - l).max()) < min_width:
                return dict(status="UNDECIDED", boxes=n, time=time.time() - t0, counterexample=None)
            todo += list(_split(l, h, scale))
        if n > max_boxes:
            return dict(status="UNDECIDED", boxes=n, time=time.time() - t0, counterexample=None)
    return dict(status="CERTIFIED", boxes=n, time=time.time() - t0, counterexample=None)


def certified_lower_end(mod, lo, hi, thr=0.0, tol=(1e-3, 0, 0.02), batch=8, axis=0):
    """Smallest r* such that f <= thr is PROVEN on {x in [lo, hi] : x[axis] >= r*} (single BaB pass).
    A box is split along its widest dimension relative to the domain; boxes entirely below the highest
    known failure are pruned. Failure = a concrete violating point, or an unresolved box narrower than tol
    in every dimension (conservative). Returns dict(r_star, boxes, time, violation)."""
    B = bounds(mod, lo.numel()); t0 = time.time()
    lo, hi = lo.view(-1), hi.view(-1); scale = (hi - lo).clamp(min=1e-12); tol = torch.tensor(tol)
    boxes = [(lo, hi)]; worst = float(lo[axis]); viol = None; n = 0
    while boxes:
        boxes = [b for b in boxes if float(b[1][axis]) > worst]
        if not boxes: break
        boxes.sort(key=lambda b: -float(b[1][axis]))
        cur, boxes = boxes[:batch], boxes[batch:]
        L = torch.stack([a for a, _ in cur]); H = torch.stack([b for _, b in cur])
        lb, ub = B(L, H); n += len(cur)
        with torch.no_grad():
            v = mod((L + H) / 2).view(-1)
        for (l, h), u, val in zip(cur, ub.tolist(), v.tolist()):
            if u <= thr: continue
            c = (l + h) / 2
            if val > thr:
                if float(c[axis]) > worst: worst, viol = float(c[axis]), c.tolist()
                l2 = l.clone(); l2[axis] = c[axis]
                if float(h[axis] - c[axis]) > float(tol[axis]): boxes.append((l2, h))
                continue
            w = h - l
            if bool((w <= tol).all()):
                worst = max(worst, float(h[axis])); continue
            rel = torch.where(w > tol, w / scale, torch.zeros_like(w)); d = int(torch.argmax(rel))
            m = (l[d] + h[d]) / 2; h1 = h.clone(); h1[d] = m; l2 = l.clone(); l2[d] = m
            boxes += [(l, h1), (l2, h)]
    return dict(r_star=worst, boxes=n, time=time.time() - t0, violation=viol)
