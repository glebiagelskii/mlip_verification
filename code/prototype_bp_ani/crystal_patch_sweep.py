"""Certificate 2 sweep: patched vs original teacher on the thermal box. Writes crystal_patch_sweep.csv."""
import sys, time, json
sys.path.insert(0, "/home/claude/crown_mlip")
from crystal_setup import *
import pandas as pd
from diffverify import DiffDelta, NaiveDelta
from certify import Certifier
from monomer import bab_eps
from crystal_patch_cert import load


def lower_bound(D, dim, delta, n=20000, seed=0):
    g = torch.Generator().manual_seed(seed)
    pts = torch.cat([(torch.rand(n, dim, generator=g) * 2 - 1), torch.where(torch.rand(4096, dim, generator=g) < 0.5, -1., 1.)]) * delta
    with torch.no_grad(): return float(torch.cat([D(c) for c in pts.split(4096)]).abs().max())


def one_box(D, dim, delta):
    lb, ub = Certifier(D, dim, "CROWN").bounds(torch.full((1, dim), -delta), torch.full((1, dim), delta))
    return float(torch.maximum(ub.abs(), lb.abs()))


def run(patches=("patch_light", "patch_main"), nds=(4, 16), deltas=(0.01, 0.02, 0.05, 0.1), max_boxes=1500, out="crystal_patch_sweep.csv"):
    rows = []
    for which in patches:
        for nd in nds:
            T, P = load(nd, "teacher"), load(nd, which); dim = 3 * nd
            for delta in deltas:
                Dd, Dn = DiffDelta(T, P).eval(), NaiveDelta(T, P).eval()
                low = lower_bound(Dd, dim, delta)
                t0 = time.time(); naive = one_box(Dn, dim, delta); tn = time.time() - t0
                t0 = time.time(); diff1 = one_box(Dd, dim, delta); td = time.time() - t0
                lo, hi = torch.full((dim,), -delta), torch.full((dim,), delta)
                res = bab_eps(Certifier(Dd, dim, "CROWN"), Dd, lo, hi, hi - lo, rel_slack=0.25, abs_slack=1e-4,
                              batch=64, max_boxes=max_boxes, min_rel=1e-3)
                low = max(low, res["eps_seen"]); bab = min(res["eps_cert"], diff1)
                rows.append(dict(patch=which, neighbours_displaced=nd, dims=dim, delta_A=delta,
                                 true_max_lower_bound_meV=1e3 * low, naive_one_box_meV=1e3 * naive,
                                 diff_one_box_meV=1e3 * diff1, diff_bab_meV=1e3 * bab, bab_boxes=res["boxes"],
                                 ratio_naive=naive / low, ratio_diff_one_box=diff1 / low, ratio_diff_bab=bab / low,
                                 s_naive=round(tn, 1), s_diff_one_box=round(td, 1), s_bab=res["seconds"]))
                print(json.dumps(rows[-1]), flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    return pd.DataFrame(rows)
