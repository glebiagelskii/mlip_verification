"""Certified change of the compression curve under quantisation.
Path: one first-shell neighbour of a diamond-lattice Si atom moved along its bond to distance r, rest fixed
(as certificate 1). For each quantised model Q and each r-segment [lo, hi], certify
  eps = max |[Q(r) - Q(r0)] - [T(r) - T(r0)]|  over the segment  (r0 = lattice bond length)
with the difference graph (Lemma 1 + Taylor relaxation) and 1-D branch and bound; also record the sampled curves.
usage: python quant_path.py OUT.json"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.environ["CS_WORKDIR"]
sys.path[:0] = [f"{W}/.cache/vendor", HERE, f"{W}/.cache/crown_mlip"]
import numpy as np, torch, torch.nn as nn
import run_cert2 as rc2
from tanhdiff2 import TanhDiff2Op
from nep_torch import NEP1, NEPSite
from cert3d import eps_bab
rc2.TanhDiffOp = TanhDiff2Op
torch.set_num_threads(2)
T, R0 = rc2.T, rc2.R0
SCHEMES = ["fp16", "bf16", "int8_pc", "int8_pt", "int4_pc"]
rhat = R0[0] / R0[0].norm(); r_eq = float(R0[0].norm())


class OnPath(nn.Module):
    def __init__(self, D):
        super().__init__(); self.D = D; self.register_buffer("rhat", rhat.view(1, 3))
    def forward(self, r): return self.D((r - r_eq) * self.rhat)


if __name__ == "__main__":
    out = sys.argv[1]; S = NEPSite(T, R0, 1)
    edges = np.round(np.arange(1.10, 2.601, 0.05), 3)
    res = {"edges": edges.tolist(), "r_eq": r_eq, "schemes": {}}
    rr = torch.linspace(1.10, 2.60, 1501).view(-1, 1)
    with torch.no_grad():
        res["r"] = rr.view(-1).tolist(); res["E_orig"] = (S((rr - r_eq) * rhat.view(1, 3))).view(-1).tolist()
    for s in SCHEMES:
        m = NEP1(f"{HERE}/quant/Si_NEP4_3body_{s}.txt"); D = OnPath(rc2.DiffSite(S, m.lin0, m.lin1, 3)).eval()
        P = NEPSite(T, R0, 1, net=(m.lin0, m.lin1))
        with torch.no_grad():
            dense = D(rr).view(-1); Eq = P((rr - r_eq) * rhat.view(1, 3)).view(-1)
        segs = []; t0 = time.time()
        for lo, hi in zip(edges[:-1], edges[1:]):
            m_ = (rr.view(-1) >= lo) & (rr.view(-1) <= hi); seen = float(dense[m_].abs().max())
            r_ = eps_bab(D, torch.tensor([lo]), torch.tensor([hi]), max_boxes=200, batch=16, rel_slack=0.10,
                         abs_slack=2e-5, n_split0=(1,), seen0=seen)
            segs.append(dict(lo=float(lo), hi=float(hi), eps_cert=r_["eps_cert"], max_seen=max(seen, r_["eps_seen"])))
        res["schemes"][s] = dict(E=Eq.tolist(), dE=dense.tolist(), segments=segs)
        print(s, "segments", len(segs), "time", round(time.time() - t0, 1), "max eps (meV)",
              round(max(x["eps_cert"] for x in segs) * 1e3, 3), "all eps >= seen:",
              all(x["eps_cert"] >= x["max_seen"] - 1e-12 for x in segs), flush=True)
        json.dump(res, open(out, "w"))
