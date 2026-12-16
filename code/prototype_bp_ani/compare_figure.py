import json, torch, warnings, matplotlib; warnings.filterwarnings("ignore"); matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchani.arch import simple_ani
from torchani.models import SYMBOLS_2X_ZNUM_ORDER
from ani_dimer import ani2x
from ani_water_generic import torchani_water_model
m2 = simple_ani(lot="wb97x-631gd", symbols=SYMBOLS_2X_ZNUM_ORDER, ensemble_size=8, dispersion=False,
                repulsion=True, strategy="pyaev", neighborlist="all_pairs", periodic_table_index=True)
m2.load_state_dict(torch.load("ani2xr.pt", map_location="cpu", weights_only=True)); m2.eval()
a, b = json.load(open("water_radius.json")), json.load(open("ani2xr_water.json"))
r = torch.linspace(0.05, 1.6, 3101).view(-1, 1)
e1 = torchani_water_model(ani2x(), r).view(-1); e1 -= e1.min()
e2 = torchani_water_model(m2, r).view(-1); e2 -= e2.min()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, (A, lim) in enumerate([(ax[0], (0, 30)), (ax[1], (0.5, 2000))]):
    A.plot(r.view(-1), e1, "C3", label="ANI-2x")
    A.plot(r.view(-1), e2, "C0", label="ANI-2xr (repulsion added)")
    A.axvspan(a["CROWN-IBP"]["certified_radius"], a["r_rep"], color="C3", alpha=0.12,
              label=f"ANI-2x certified repulsive: [{a['CROWN-IBP']['certified_radius']:.3f}, {a['r_rep']:.3f}] Å")
    A.axvspan(0.05, b["r_rep"], ymin=0, ymax=0.04, color="C0", alpha=0.6,
              label=f"ANI-2xr certified repulsive: [0.05, {b['r_rep']:.3f}] Å (whole interval)")
    A.set_xlabel("O–H1 distance r (Å), rest of H₂O fixed"); A.set_ylabel("E − E_min (eV)")
    if k == 1: A.set_yscale("log")
    A.set_ylim(*lim)
ax[0].legend(fontsize=7, loc="upper right"); ax[0].set_title("Linear scale", fontsize=10); ax[1].set_title("Log scale", fontsize=10)
plt.tight_layout(); plt.savefig("ani2x_vs_ani2xr_water.png", dpi=150)
