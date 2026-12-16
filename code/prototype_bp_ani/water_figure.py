import json, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ani_water import torchani_water
res = json.load(open("water_radius.json"))
r = torch.linspace(0.15, 1.6, 1451).view(-1, 1)
e = torchani_water(r).view(-1); e = e - e.min()
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(r.view(-1), e, "C0", label="ANI-2x (raw TorchANI)")
rs = res["CROWN-IBP"]["certified_radius"]
ax.axvspan(rs, res["r_rep"], color="C2", alpha=0.15, label=f"dE/dr ≤ 0 certified on [{rs:.4f}, {res['r_rep']:.3f}] Å")
ax.axvline(res["r_eq"], color="k", ls=":", lw=1, label=f"r_eq = {res['r_eq']:.3f} Å")
ax.annotate("hole: energy falls\nas atoms fuse", xy=(0.3, 5.75), xytext=(0.2, 1.5), arrowprops=dict(arrowstyle="->"), fontsize=8)
ax.set_xlabel("O–H1 distance r (Å), rest of H₂O fixed"); ax.set_ylabel("E − E_min (eV)")
ax.set_title("ANI-2x water: compressing one O–H bond", fontsize=10); ax.legend(fontsize=7, loc="upper right")
plt.tight_layout(); plt.savefig("ani2x_water_OH.png", dpi=150)
