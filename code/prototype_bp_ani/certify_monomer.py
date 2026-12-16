"""Certify |Delta| <= eps over the full thermal configuration box of H2O, for ensemble -> member k.

usage: python certify_monomer.py k [k ...]     (members to test as students)
"""
import sys, json, math, time, warnings, torch
warnings.filterwarnings("ignore")
from ani_dimer import ani2x
from monomer import Monomer, Delta, bab_eps
from certify import Certifier

m = ani2x()
T = Monomer(m, list(range(8)))
# teacher equilibrium on a fine grid
g = torch.stack(torch.meshgrid(torch.linspace(0.93, 1.0, 71), torch.linspace(0.93, 1.0, 71),
                               torch.linspace(math.radians(98), math.radians(110), 121), indexing="ij"), -1).view(-1, 3)
with torch.no_grad(): e = torch.cat([T(c) for c in g.split(20000)]).view(-1)
x0 = g[e.argmin()].view(1, 3)
lo = torch.tensor([0.87, 0.87, math.radians(94.5)]); hi = torch.tensor([1.07, 1.07, math.radians(114.5)])
scale = hi - lo
dense = torch.stack(torch.meshgrid(*[torch.linspace(float(a), float(b), 41) for a, b in zip(lo, hi)], indexing="ij"), -1).view(-1, 3)
out = {"x0": [round(float(v), 5) for v in x0.view(-1)], "theta0_deg": round(math.degrees(float(x0[0, 2])), 2),
       "box": {"r1": [0.87, 1.07], "r2": [0.87, 1.07], "theta_deg": [94.5, 114.5]}}
print(out, flush=True)
for k in [int(a) for a in sys.argv[1:]]:
    D = Delta(T, Monomer(m, [k]), x0).eval()
    with torch.no_grad(): d_dense = float(torch.cat([D(c) for c in dense.split(20000)]).abs().max())
    res = bab_eps(Certifier(D, 3, "CROWN-IBP"), D, lo, hi, scale)
    res["eps_dense_41cubed"] = d_dense
    out[f"member{k}"] = res
    print(k, json.dumps({a: (round(b, 5) if isinstance(b, float) else b) for a, b in res.items() if a != "loosest_box"}), flush=True)
    json.dump(out, open("monomer_cert.json", "w"), indent=1)
