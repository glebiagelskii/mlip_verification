import json, time, warnings, os, torch
os.environ["TORCHANI_NO_WARN_EXTENSIONS"] = "1"; warnings.filterwarnings("ignore")
from ani_water import Water1D, torchani_water
from certify import Certifier, certified_lower_end
r = torch.linspace(0.05, 1.5, 14501).unsqueeze(1)
with torch.no_grad():
    e = Water1D()(r).squeeze(1); d = Water1D(deriv=True)(r).squeeze(1)
rv = r.squeeze(1); r_eq = float(rv[e.argmin()]); e_eq = float(e.min())
r_rep = round(r_eq - 0.1, 3)
pos = (d > 0) & (rv < r_rep); dense_turn = float(rv[pos].max()) if pos.any() else None
res = {"r_eq": r_eq, "r_rep": r_rep, "dense_turnover": dense_turn}
for meth in ["CROWN-IBP"]:
    t0 = time.time(); c = Certifier(Water1D(deriv=True), 1, meth)
    r_star, nbox, viol = certified_lower_end(c, 0.05, r_rep, tol=2e-5, batch=64)
    res[meth] = {"certified_radius": round(r_star, 4), "boxes": nbox, "seconds": round(time.time() - t0, 1)}
    print(meth, res[meth], flush=True)
wall = (rv >= res["CROWN-IBP"]["certified_radius"]) & (rv <= r_rep)
res["E_wall_max_rel_eq_eV"] = round(float(e[wall].max()) - e_eq, 3)
for x in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    res[f"E({x})-E_eq"] = round(float(e[(rv - x).abs().argmin()]) - e_eq, 3)
print(res); json.dump(res, open("water_radius.json", "w"), indent=1)
