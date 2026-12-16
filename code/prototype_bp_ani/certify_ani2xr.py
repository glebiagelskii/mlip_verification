"""Certify ANI-2xr (TorchANI's 'added repulsion, smoother PES' model) on the H2O O-H
compression test and compare with ANI-2x.

usage: python certify_ani2xr.py /path/to/ani2xr.pt
"""
import sys, json, time, warnings, torch
warnings.filterwarnings("ignore")
import erf_bound                                   # registers sound bounds for erf (GELU)
from torchani.arch import simple_ani
from torchani.models import SYMBOLS_2X_ZNUM_ORDER
from ani_water_generic import WaterGeneric, torchani_water_model
from certify import Certifier, certified_lower_end

m = simple_ani(lot="wb97x-631gd", symbols=SYMBOLS_2X_ZNUM_ORDER, ensemble_size=8, dispersion=False,
               repulsion=True, strategy="pyaev", neighborlist="all_pairs", periodic_table_index=True)
m.load_state_dict(torch.load(sys.argv[1], map_location="cpu", weights_only=True)); m.eval().requires_grad_(False)

r = torch.linspace(0.05, 1.5, 14501).unsqueeze(1)
with torch.no_grad():
    e = WaterGeneric(m)(r).squeeze(1); d = WaterGeneric(m, deriv=True)(r).squeeze(1)
ref = torchani_water_model(m, r).squeeze(1)
rv = r.squeeze(1); off = (e - ref).mean()
res = {"validation_max_dev_eV": float((e - ref - off).abs().max())}
r_eq = float(rv[e.argmin()]); e_eq = float(e.min()); r_rep = round(r_eq - 0.1, 3)
pos = (d > 0) & (rv < r_rep)
res.update(r_eq=r_eq, r_rep=r_rep, dense_turnover=float(rv[pos].max()) if pos.any() else None)
t0 = time.time(); c = Certifier(WaterGeneric(m, deriv=True), 1, "CROWN-IBP")
r_star, nbox, viol = certified_lower_end(c, 0.05, r_rep, tol=2e-5, batch=64, init_width=0.005)
res.update(certified_radius=round(r_star, 4), boxes=nbox, seconds=round(time.time() - t0, 1))
for x in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    res[f"E({x})-E_eq"] = round(float(e[(rv - x).abs().argmin()]) - e_eq, 3)
print(json.dumps(res, indent=1)); json.dump(res, open("ani2xr_water.json", "w"), indent=1)
