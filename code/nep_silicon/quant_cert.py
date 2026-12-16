"""Certificates for the quantised silicon NEPs.
usage: python quant_cert.py cert2 OUT.json NDS DELTAS [MAX_BOXES] [TIME_CAP_S]
       python quant_cert.py cert1 OUT.json
cert2: |[Q(u)-Q(0)] - [T(u)-T(0)]| <= eps over boxes u in [-delta, delta]^(3 nd) (first nd neighbours of
       the diamond lattice displaced), difference graph with the Lemma 1 / Taylor relaxation + branch and bound,
       against bounding both networks separately on one box; lower bound from sampling + gradient ascent.
cert1: certified repulsion radius r* (dE/dr <= 0 on [r*, 2.25] A) for each quantised model, 1-D and 2-D."""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.environ["CS_WORKDIR"]
sys.path[:0] = [f"{W}/.cache/vendor", HERE, f"{W}/.cache/crown_mlip"]
import torch
import run_cert2 as rc2
from tanhdiff2 import TanhDiff2Op
from nep_torch import NEP1, NEPSite
from nep_cert import PathDeriv
from cert3d import eps_bab, certified_lower_end
rc2.TanhDiffOp = TanhDiff2Op
torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
T, R0 = rc2.T, rc2.R0
SCHEMES = ["fp16", "bf16", "int8_pc", "int8_pt", "int4_pc"]


def qnet(s):
    m = NEP1(f"{HERE}/quant/Si_NEP4_3body_{s}.txt"); return m.lin0, m.lin1


def cert2(out, nds, deltas, max_boxes=800, cap=None):
    rows = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["scheme"], r["dims"], r["delta_A"]) for r in rows}; t_start = time.time()
    for nd in nds:
        for delta in deltas:
            for s in SCHEMES:
                dim = 3 * nd
                if (s, dim, delta) in done: continue
                if cap and time.time() - t_start > cap:
                    print("time cap reached", flush=True); return
                l0, l1 = qnet(s)
                S = NEPSite(T, R0, nd); D = rc2.DiffSite(S, l0, l1, dim); Nv = rc2.NaiveSite(S, l0, l1, nd)
                t0 = time.time()
                tm = rc2.true_max(Nv, dim, delta, n=20000 if nd == 4 else 8000, n_ascent=6, steps=80)
                one = rc2.one_box(D, dim, delta); naive1 = rc2.one_box(Nv, dim, delta)
                lo, hi = torch.full((dim,), -delta), torch.full((dim,), delta)
                res = eps_bab(D, lo, hi, max_boxes=max_boxes, batch=16 if nd == 4 else 4, rel_slack=0.25,
                              abs_slack=1e-5, n_split0=(1,) * dim, seen0=tm)
                eps = min(res["eps_cert"], one); tm = max(tm, res["eps_seen"])
                row = dict(scheme=s, dims=dim, delta_A=delta, lattice_offset_meV=float(D.c) * 1e3,
                           true_max_lower_meV=tm * 1e3, naive_one_box_meV=naive1 * 1e3, diff_one_box_meV=one * 1e3,
                           diff_bab_meV=eps * 1e3, ratio_naive=naive1 / tm, ratio_one_box=one / tm, ratio_bab=eps / tm,
                           bab_boxes=res["boxes"], time_s=round(time.time() - t0, 1))
                rows.append(row); json.dump(rows, open(out, "w"), indent=1)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def cert1(out):
    rows = []
    for name, lin in [("original", None)] + [(s, qnet(s)) for s in SCHEMES]:
        for dom in ("1-D", "2-D"):
            tr = dom == "2-D"; M = PathDeriv(T, R0, lin=lin, transverse=tr)
            lo = torch.tensor([1.0, -0.2][: 1 + tr]); hi = torch.tensor([2.25, 0.2][: 1 + tr])
            tol = (1e-3, 0.0125)[: 1 + tr]
            r = certified_lower_end(M, lo, hi, thr=0.0, tol=tol, batch=8)
            rows.append(dict(model=name, domain=dom, certified_r_star=r["r_star"], highest_violation=r["violation"],
                             boxes=r["boxes"], time_s=round(r["time"], 1)))
            json.dump(rows, open(out, "w"), indent=1); print(rows[-1], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cert1":
        cert1(sys.argv[2])
    else:
        out = sys.argv[2]; nds = [int(x) for x in sys.argv[3].split(",")]; deltas = [float(x) for x in sys.argv[4].split(",")]
        mb = int(sys.argv[5]) if len(sys.argv) > 5 else 800; cap = float(sys.argv[6]) if len(sys.argv) > 6 else None
        cert2(out, nds, deltas, mb, cap)
