"""Certified repulsion radius r* for every ANI-2x element pair.

r* = smallest r such that dE/dr <= 0 is PROVEN (auto_LiRPA CROWN + branch-and-bound)
on [r, r_rep], where r_rep = r_eq - 0.1 A and r_eq is the dimer minimum. Valid for
r < 5.1 A (the AEV cutoff); all intervals used here are well inside it.
"""
import json, time, warnings, itertools, os
os.environ["TORCHANI_NO_WARN_EXTENSIONS"] = "1"
warnings.filterwarnings("ignore")
import torch
from ani_dimer import ANIDimer, ani2x
from certify import Certifier, certified_lower_end

syms = list(ani2x().symbols)
pairs = list(itertools.combinations_with_replacement(syms, 2))
out = {}
rr = torch.linspace(0.05, 4.0, 39501).unsqueeze(1)
for sa, sb in pairs:
    t0 = time.time()
    E, D = ANIDimer(sa, sb), ANIDimer(sa, sb, deriv=True)
    with torch.no_grad():
        e = E(rr).squeeze(1); d = D(rr).squeeze(1)
    r = rr.squeeze(1)
    mask = r >= 0.5
    r_eq = float(r[mask][e[mask].argmin()])
    r_rep = max(r_eq - 0.1, 0.35)
    c = Certifier(D, 1, "CROWN-IBP")
    try:
        r_star, nbox, viol = certified_lower_end(c, 0.05, r_rep, tol=2e-4, batch=64)
    except Exception as ex:
        out[f"{sa}-{sb}"] = {"error": f"{type(ex).__name__}: {str(ex)[:120]}"}; print(sa, sb, out[f"{sa}-{sb}"]); continue
    hi = r_star
    # dense-evaluation comparison and wall height
    pos = (d > 0) & (r < r_rep)
    dense_turn = float(r[pos].max()) if pos.any() else None
    wall = (r >= hi) & (r <= r_rep)
    out[f"{sa}-{sb}"] = {"r_eq": round(r_eq, 3), "r_rep": round(r_rep, 3),
                         "certified_radius": round(hi, 4), "dense_turnover": dense_turn,
                         "E_wall_max_eV": round(float(e[wall].max()), 2),
                         "E_at_0.1A_eV": round(float(e[(r - 0.1).abs().argmin()]), 2),
                         "boxes": nbox, "seconds": round(time.time() - t0, 1)}
    print(sa, sb, out[f"{sa}-{sb}"], flush=True)
json.dump(out, open("ani_radius.json", "w"), indent=1)
