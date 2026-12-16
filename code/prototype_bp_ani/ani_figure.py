import json, torch, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ani_dimer import torchani_dimer
d = json.load(open("ani_radius.json"))
r = torch.linspace(0.1, 3.0, 2901).view(-1, 1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, c in zip(["H-H", "H-C", "H-O", "H-Cl"], ["C0", "C1", "C2", "C3"]):
    a, b = k.split("-"); e = torchani_dimer(a, b, r).view(-1).numpy()
    ax[0].plot(r.view(-1), e, c, label=k)
    rs = d[k]["certified_radius"]; ax[0].axvline(rs, color=c, ls=":", lw=1)
for k, c in zip(["C-C", "C-N", "C-S", "O-Cl"], ["C4", "C5", "C6", "C7"]):
    a, b = k.split("-"); e = torchani_dimer(a, b, r).view(-1).numpy()
    ax[1].plot(r.view(-1), e, c, label=k)
for a, t in zip(ax, ["X–H pairs (dotted: certified repulsion radius)", "Heavy-element pairs (off-distribution for ANI)"]):
    a.axhline(0, color="k", lw=0.5); a.set_xlabel("r (Å)"); a.set_ylabel("E − E(separated) (eV)"); a.set_title(t, fontsize=10); a.legend(fontsize=8)
ax[0].set_ylim(-6, 12); ax[1].set_ylim(-2, 14)
plt.tight_layout(); plt.savefig("ani2x_dimers.png", dpi=150)
r2 = torch.tensor([0.3, 0.4, 0.5, 0.6, 0.7, 0.74, 0.8, 1.0]).view(-1, 1)
print("H-H raw TorchANI (eV):", [round(x, 2) for x in torchani_dimer("H", "H", r2).view(-1).tolist()])
