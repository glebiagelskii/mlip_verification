"""Plot Delta(r) = relative-energy difference ANI-2x minus ANI-2xr, with the certified eps bands."""
import json, sys, warnings, torch, matplotlib
warnings.filterwarnings("ignore"); matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchani.arch import simple_ani
from torchani.models import SYMBOLS_2X_ZNUM_ORDER
from ani_dimer import ani2x
from equivalence import Difference

mB = simple_ani(lot="wb97x-631gd", symbols=SYMBOLS_2X_ZNUM_ORDER, ensemble_size=8, dispersion=False,
                repulsion=True, strategy="pyaev", neighborlist="all_pairs", periodic_table_index=True)
mB.load_state_dict(torch.load(sys.argv[1], map_location="cpu", weights_only=True)); mB.eval()
D = Difference(ani2x(), mB).eval()
res = json.load(open("equivalence.json"))
r = torch.linspace(0.45, 1.25, 4001).view(-1, 1)
with torch.no_grad():
    d = D(r).view(-1) * 1000.0     # meV
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
cols = ["C2", "C0", "C1", "C3"]
for A, (ylim, title, log) in zip(ax, [((-60, 60), "Near equilibrium (meV)", False),
                                      ((1e-2, 2e5), "|Δ| over the whole slice (meV, log)", True)]):
    y = d.abs() if log else d
    A.plot(r.view(-1), y, "k", lw=1.2, label="Δ(r), dense evaluation" if not log else "|Δ(r)|")
    for (name, v), c in zip(res.items(), cols):
        a, b = [float(x) for x in name.split("[")[1].rstrip("]").split(",")]
        e = v["eps_cert"] * 1000.0
        if log:
            A.hlines(e, a, b, colors=c, lw=3, label=f"certified ε on [{a:.2f}, {b:.2f}]: {e:.3g} meV")
        elif b <= 1.25 and a >= 0.8:
            A.fill_between([a, b], [-e, -e], [e, e], color=c, alpha=0.15,
                           label=f"proven |Δ| ≤ {e:.3g} meV on [{a:.2f}, {b:.2f}] Å")
    A.axvline(0.9634, color="k", ls=":", lw=1)
    A.set_xlabel("O–H1 distance r (Å), rest of H₂O fixed"); A.set_title(title, fontsize=10)
    if log: A.set_yscale("log")
    A.set_ylim(*ylim); A.legend(fontsize=7, loc="upper right")
ax[0].set_xlim(0.78, 1.22); ax[0].set_ylabel("Δ = [E₂ₓ − E₂ₓ(r₀)] − [E₂ₓᵣ − E₂ₓᵣ(r₀)]")
plt.tight_layout(); plt.savefig("equivalence_water.png", dpi=150)
