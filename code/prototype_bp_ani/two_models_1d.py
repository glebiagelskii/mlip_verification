"""Bounded gap between two independently trained models along a 1-D path (the 'unrelated / path' cell).

  Delta(r) = [E_A(r) - E_A(r0)] - [E_B(r) - E_B(r0)],  certified max |Delta| on intervals of r,
  bounding A - B - c as one graph (the networks share no weights), branch and bound in r
  (certify_eps from equivalence.py; float32 auto_LiRPA, as in the prototype).

Tests
  bp   : toy Behler-Parrinello dimers, model A (trained on r >= 1.0 A) vs model B (r >= 1.5 A), r0 = 2.0 A
  ani  : pairs of ANI-2x ensemble members (each a separately trained network) on the H2O O-H stretch,
         r0 = 0.9634 A (one O-H length varies, rest of the molecule fixed)
usage: python two_models_1d.py bp|ani OUT.json
"""
import sys, json, time, warnings
warnings.filterwarnings("ignore")
import torch, torch.nn as nn
from certify import Certifier
from equivalence import certify_eps


class RelDiff(nn.Module):
    def __init__(self, A, B, r0):
        super().__init__(); self.A, self.B = A, B
        with torch.no_grad(): c = (A(torch.tensor([[r0]])) - B(torch.tensor([[r0]]))).view(1, 1)
        self.register_buffer("c", c)
    def forward(self, r): return self.A(r) - self.B(r) - self.c


def run(D, intervals, method, out, tag, rows):
    for p in D.parameters(): p.requires_grad_(False)
    cert = Certifier(D.eval(), 1, method)
    for name, (a, b) in intervals.items():
        r = torch.linspace(a, b, 4001).view(-1, 1)
        with torch.no_grad(): dense = float(D(r).abs().max())
        res = certify_eps(cert, D, a, b)
        row = dict(test=tag, interval=name, lo_A=a, hi_A=b, eps_cert_meV=res["eps_cert"] * 1e3,
                   max_dense_meV=dense * 1e3, ratio=res["eps_cert"] / max(dense, 1e-12), boxes=res["boxes"],
                   seconds=res["seconds"])
        rows.append(row); json.dump(rows, open(out, "w"), indent=1)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    which, out = sys.argv[1], sys.argv[2]; rows = []
    if which == "bp":
        from bp_model import BP, Dimer
        A, B = BP(), BP(); A.load_state_dict(torch.load("bp_A.pt")); B.load_state_dict(torch.load("bp_B.pt"))
        D = RelDiff(Dimer(A), Dimer(B), 2.0)
        run(D, {"both trained [1.5, 4.0]": (1.5, 4.0), "only A trained [1.0, 1.5]": (1.0, 1.5),
                "neither trained [0.6, 1.0]": (0.6, 1.0)}, "CROWN", out, "BP dimer A vs B", rows)
    else:
        import erf_bound
        from ani_dimer import ani2x
        from ani_water_generic import WaterGeneric
        m = ani2x()
        def member(i):
            w = WaterGeneric(m); w.members = nn.ModuleList([w.members[i]]); return w
        for i, j in [(0, 1), (2, 3), (4, 5), (6, 7)]:
            D = RelDiff(member(i), member(j), 0.9634)
            run(D, {"vibrational [0.85, 1.10]": (0.85, 1.10), "wide [0.80, 1.20]": (0.80, 1.20),
                    "short range [0.50, 0.80]": (0.50, 0.80)}, "CROWN-IBP", out, f"ANI-2x member {i} vs {j}", rows)
