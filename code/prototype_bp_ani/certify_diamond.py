"""Certified isotropic-compression test for diamond: dE/ds <= 0 on [s_min, s_eq - 0.02]."""
import sys, json, time, warnings, torch
warnings.filterwarnings("ignore")
import erf_bound
from torchani.arch import simple_ani
from torchani.models import SYMBOLS_2X_ZNUM_ORDER
from ani_dimer import ani2x
from diamond import DiamondANI
from certify import Certifier, certified_lower_end
S_MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
m2 = simple_ani(lot="wb97x-631gd", symbols=SYMBOLS_2X_ZNUM_ORDER, ensemble_size=8, dispersion=False,
                repulsion=True, strategy="pyaev", neighborlist="all_pairs", periodic_table_index=True)
m2.load_state_dict(torch.load("ani2xr.pt", map_location="cpu", weights_only=True)); m2.eval()
out = {}
for name, m in [("ANI-2x", ani2x()), ("ANI-2xr", m2)]:
    s = torch.linspace(S_MIN, 1.3, 8001).view(-1, 1)
    with torch.no_grad():
        e = torch.cat([DiamondANI(m, S_MIN)(c) for c in s.split(500)]).view(-1)
        d = torch.cat([DiamondANI(m, S_MIN, deriv=True)(c) for c in s.split(500)]).view(-1)
    sv = s.view(-1); i = int(e.argmin()); s_eq = float(sv[i]); s_hi = round(s_eq - 0.02, 4)
    pos = (d > 0) & (sv < s_hi)
    res = dict(s_eq=s_eq, a_eq_A=round(3.567 * s_eq, 4), s_hi=s_hi,
               dense_turnover=float(sv[pos].max()) if pos.any() else None,
               **{f"E(s={x})-E_eq_eV/atom": round(float(e[(sv - x).abs().argmin()] - e[i]), 3)
                  for x in [S_MIN, 0.6, 0.7, 0.8, 0.9]})
    t0 = time.time(); c = Certifier(DiamondANI(m, S_MIN, deriv=True), 1, "CROWN-IBP")
    s_star, nbox, viol = certified_lower_end(c, S_MIN, s_hi, tol=2e-5, batch=32, init_width=0.005)
    res.update(certified_lower_s=round(s_star, 5), boxes=nbox, seconds=round(time.time() - t0, 1),
               whole_interval_certified=bool(s_star <= S_MIN + 1e-9))
    out[name] = res; print(name, json.dumps(res), flush=True)
json.dump(out, open(f"diamond_smin{S_MIN}.json", "w"), indent=1)
