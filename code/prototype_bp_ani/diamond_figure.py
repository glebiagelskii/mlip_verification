import json, torch, warnings, matplotlib; warnings.filterwarnings("ignore"); matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchani.arch import simple_ani
from torchani.models import SYMBOLS_2X_ZNUM_ORDER
from ani_dimer import ani2x
from diamond import DiamondANI
m2 = simple_ani(lot="wb97x-631gd", symbols=SYMBOLS_2X_ZNUM_ORDER, ensemble_size=8, dispersion=False,
                repulsion=True, strategy="pyaev", neighborlist="all_pairs", periodic_table_index=True)
m2.load_state_dict(torch.load("ani2xr.pt", map_location="cpu", weights_only=True)); m2.eval()
s = torch.linspace(0.5, 1.3, 8001).view(-1, 1); sv = s.view(-1)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for name, m, c in [("ANI-2x", ani2x(), "C3"), ("ANI-2xr", m2, "C0")]:
    with torch.no_grad():
        e = torch.cat([DiamondANI(m, 0.5)(x) for x in s.split(500)]).view(-1)
        d = torch.cat([DiamondANI(m, 0.5, deriv=True)(x) for x in s.split(500)]).view(-1)
    e = e - e.min(); a = 3.567 * sv
    ax[0].plot(a, e, c, label=name); ax[1].plot(a, e, c, label=name); ax[2].plot(a, d, c, label=name)
    pos = (d > 0) & (sv < sv[e.argmin()])
    if pos.any():
        ax[1].plot(a[pos], e[pos], ".", color=c, ms=2)
        segs = []; idx = torch.nonzero(pos).view(-1).tolist()
        start = idx[0]
        for p, q in zip(idx, idx[1:] + [None]):
            if q is None or q != p + 1: segs.append((float(a[start]), float(a[p]))); start = q
        print(name, "non-monotone (dE/ds>0 below a_eq) for a in", [(round(x, 3), round(y, 3)) for x, y in segs])
ax[0].set_yscale("log"); ax[0].set_ylim(0.01, 3000); ax[0].set_title("E per atom vs lattice constant (log)")
ax[1].set_ylim(-1, 60); ax[1].set_xlim(2.8, 4.4); ax[1].set_title("Zoom; dots = dE/ds > 0 below a_eq")
ax[2].axhline(0, color="k", lw=0.5); ax[2].set_xlim(2.8, 4.4); ax[2].set_ylim(-400, 200); ax[2].set_title("dE/ds (eV/atom)")
ax[0].axvline(3.567, color="k", ls=":", lw=1, label="expt a = 3.567 Å")
for A in ax: A.set_xlabel("lattice constant a = 3.567 s (Å)"); A.legend(fontsize=8)
plt.tight_layout(); plt.savefig("diamond_compression.png", dpi=150)
