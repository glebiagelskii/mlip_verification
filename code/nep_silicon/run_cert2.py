"""Certificate 2 for the silicon NEP patches: |[P(u)-P(0)] - [T(u)-T(0)]| <= eps over thermal boxes.
usage: python run_cert2.py OUT.json  (runs both patches, nd = 4 and 16, delta = 0.01, 0.02, 0.05, 0.1)"""
import os, sys, json, time, copy, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.environ["CS_WORKDIR"]
sys.path[:0] = [f"{W}/.cache/vendor", HERE, f"{W}/.cache/crown_mlip"]
import torch, torch.nn as nn, torch.nn.functional as F
from nep_torch import NEP1, NEPSite
from diffverify import TanhDiffOp
from cert3d import eps_bab, bounds
from crystal import R0 as R0_
torch.set_default_dtype(torch.float64); torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
R0 = R0_.double()
T = NEP1(f"{HERE}/Si_2022_NEP4_3body.txt")


class DiffSite(nn.Module):
    """Lemma 1: shared descriptors, teacher activations z and differences dz, TanhDiff relaxation."""
    def __init__(self, S, l0, l1, dim):
        super().__init__(); self.S = S; T0, T1 = S.nep.lin0, S.nep.lin1
        with torch.no_grad():
            self.register_buffer("dW0", (l0.weight - T0.weight).clone()); self.register_buffer("db0", (l0.bias - T0.bias).clone())
            self.register_buffer("W1p", l1.weight.clone()); self.register_buffer("dW1", (l1.weight - T1.weight).clone())
            self.register_buffer("db1", (l1.bias - T1.bias).clone())
            q = S.descriptors(torch.zeros(1, dim))
            self.register_buffer("c", (l1(torch.tanh(l0(q))) - T1(torch.tanh(T0(q)))).view(1, 1))

    def forward(self, u):
        q = self.S.descriptors(u); z = self.S.nep.lin0(q); dz = F.linear(q, self.dW0, self.db0)
        a = torch.tanh(z); da = TanhDiffOp.apply(z, dz)
        return F.linear(da, self.W1p) + F.linear(a, self.dW1, self.db1) - self.c


class NaiveSite(nn.Module):
    def __init__(self, S, l0, l1, nd):
        super().__init__(); self.T = S; self.P = NEPSite(S.nep, R0, nd, net=(l0, l1))

    def forward(self, u): return self.P(u) - self.T(u)


def true_max(mod, dim, delta, n=20000, n_ascent=10, steps=100):
    g = torch.Generator().manual_seed(0)
    X = torch.cat([torch.rand(n, dim, generator=g) * 2 - 1, torch.where(torch.rand(4096, dim, generator=g) < 0.5, -1., 1.)]) * delta
    with torch.no_grad(): v = torch.cat([mod(x) for x in X.split(4096)]).view(-1).abs()
    best = float(v.max())
    for x0 in X[torch.topk(v, n_ascent).indices]:
        x = x0.clone().view(1, dim).requires_grad_(True); opt = torch.optim.Adam([x], lr=delta / 20)
        for _ in range(steps):
            f = -mod(x).abs().sum(); opt.zero_grad(); f.backward(); opt.step()
            with torch.no_grad(): x.data.clamp_(-delta, delta)
        with torch.no_grad(): best = max(best, float(mod(x).abs()))
    return best


def one_box(mod, dim, delta):
    lb, ub = bounds(mod, dim)(torch.full((1, dim), -delta), torch.full((1, dim), delta))
    return float(torch.maximum(ub, -lb))


if __name__ == "__main__":
    out = sys.argv[1]; rows = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["patch"], r["dims"], r["delta_A"]) for r in rows}
    for patch in ("light", "main"):
        P = NEP1(f"{HERE}/Si_NEP4_3body_patch_{patch}.txt")
        for nd in (4, 16):
            dim = 3 * nd; S = NEPSite(T, R0, nd)
            for delta in (0.01, 0.02, 0.05, 0.1):
                if (patch, dim, delta) in done: continue
                D = DiffSite(S, P.lin0, P.lin1, dim); Nv = NaiveSite(S, P.lin0, P.lin1, nd)
                t0 = time.time(); tm = true_max(Nv, dim, delta)   # same function as D; Nv is differentiable
                naive1 = one_box(Nv, dim, delta); diff1 = one_box(D, dim, delta)
                lo, hi = torch.full((dim,), -delta), torch.full((dim,), delta)
                res = eps_bab(D, lo, hi, max_boxes=1500, batch=32 if nd == 4 else 16, rel_slack=0.25, abs_slack=1e-4,
                              n_split0=(1,) * dim, seen0=tm)
                eps = min(res["eps_cert"], diff1); tm = max(tm, res["eps_seen"])
                row = dict(patch=patch, dims=dim, delta_A=delta, true_max_lower_meV=tm * 1e3, naive_one_box_meV=naive1 * 1e3,
                           diff_one_box_meV=diff1 * 1e3, diff_bab_meV=eps * 1e3, ratio_naive=naive1 / tm,
                           ratio_diff_one_box=diff1 / tm, ratio_diff_bab=eps / tm, bab_boxes=res["boxes"],
                           time_s=round(time.time() - t0, 1))
                rows.append(row); json.dump(rows, open(out, "w"), indent=1)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
