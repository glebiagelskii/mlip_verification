"""Certificate 2 (final): Lemma 1 + Taylor difference relaxation (tanhdiff2), branch and bound.
Models: the two hole-moving patches and one certifiability-aware patch. Writes nep_cert2_final.json."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.environ["CS_WORKDIR"]
sys.path[:0] = [f"{W}/.cache/vendor", HERE, f"{W}/.cache/crown_mlip"]
import torch
import run_cert2 as rc2
from tanhdiff2 import TanhDiff2Op
from nep_torch import NEP1, NEPSite
from cert3d import eps_bab
rc2.TanhDiffOp = TanhDiff2Op          # DiffSite now uses the combined relaxation
torch.set_num_threads(2)
T, R0 = rc2.T, rc2.R0


def patch_nets():
    out = {}
    for k in ("light", "main"):
        P = NEP1(f"{HERE}/Si_NEP4_3body_patch_{k}.txt"); out[f"hole-moving {k}"] = (P.lin0, P.lin1)
    sd = torch.load(f"{HERE}/patches_dz.pt")["mu=0.3, lam_dz=1.0"]
    import copy
    l0, l1 = copy.deepcopy(T.lin0), copy.deepcopy(T.lin1); l0.load_state_dict(sd[0]); l1.load_state_dict(sd[1])
    out["certifiability-aware"] = (l0, l1)
    return out


if __name__ == "__main__":
    out = f"{HERE}/nep_cert2_final.json"; rows = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["patch"], r["dims"], r["delta_A"]) for r in rows}
    jobs = [(nd, d) for nd in (4,) for d in (0.01, 0.02, 0.05)]   # 48-D BaB too slow here; see one-box run
    for name, (l0, l1) in patch_nets().items():
        for nd, delta in jobs:
            dim = 3 * nd
            if (name, dim, delta) in done: continue
            S = NEPSite(T, R0, nd); D = rc2.DiffSite(S, l0, l1, dim); Nv = rc2.NaiveSite(S, l0, l1, nd)
            t0 = time.time(); tm = rc2.true_max(Nv, dim, delta, n_ascent=6, steps=80)
            one = rc2.one_box(D, dim, delta); naive1 = rc2.one_box(Nv, dim, delta)
            lo, hi = torch.full((dim,), -delta), torch.full((dim,), delta)
            res = eps_bab(D, lo, hi, max_boxes=800 if nd == 4 else 300, batch=16 if nd == 4 else 4,
                          rel_slack=0.25, abs_slack=1e-4, n_split0=(1,) * dim, seen0=tm)
            eps = min(res["eps_cert"], one); tm = max(tm, res["eps_seen"])
            row = dict(patch=name, dims=dim, delta_A=delta, true_max_lower_meV=tm * 1e3, naive_one_box_meV=naive1 * 1e3,
                       diff_one_box_meV=one * 1e3, diff_bab_meV=eps * 1e3, ratio_naive=naive1 / tm, ratio_one_box=one / tm,
                       ratio_bab=eps / tm, bab_boxes=res["boxes"], time_s=round(time.time() - t0, 1))
            rows.append(row); json.dump(rows, open(out, "w"), indent=1)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
