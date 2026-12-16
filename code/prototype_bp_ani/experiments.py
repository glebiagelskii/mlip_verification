"""Run certification experiments and write results.json + figures."""
import json, math, time, torch
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bp_model import BP, Dimer, DimerDeriv, Trimer, Fault, morse
from certify import Certifier

torch.manual_seed(0)


def load(tag, fault=None):
    bp = BP(fault=fault); bp.load_state_dict(torch.load(f"bp_{tag}.pt")); bp.eval()
    for p in bp.parameters(): p.requires_grad_(False)
    return bp


models = {"A (wall sampled)": load("A"),
          "B (wall unsampled)": load("B"),
          "A + planted fault": load("A", fault=Fault())}
R_LO, R_HI, THR = 0.6, 1.4, 0.0          # P1: E_dimer(r) >= 0 eV on [0.6, 1.4] A
D_LO, D_HI = 0.6, 1.9                    # P2: dE/dr <= 0 on [0.6, 1.9] A
results = {}

# ---------- dense curves + standard scans ----------
rr = torch.linspace(0.5, 4.8, 43001).unsqueeze(1)
curves = {}
for name, bp in models.items():
    with torch.no_grad():
        curves[name] = Dimer(bp)(rr).squeeze(1).numpy()
scan = {}
for name, bp in models.items():
    scan[name] = {}
    for step in [0.05, 0.02, 0.01, 0.001]:
        r = torch.arange(R_LO, R_HI + 1e-9, step).unsqueeze(1)
        with torch.no_grad():
            e = Dimer(bp)(r).squeeze(1)
        scan[name][f"{step}"] = {"min_E": float(e.min()), "violation_found": bool((e < THR).any())}
results["scans_P1"] = scan

# ---------- P1 and P2 certification ----------
for prop in ["P1_energy_floor", "P2_monotone_repulsion"]:
    results[prop] = {}
    for name, bp in models.items():
        results[prop][name] = {}
        for method in ["IBP", "CROWN"]:
            if prop.startswith("P1"):
                c = Certifier(Dimer(bp), 1, method)
                out = c.run([R_LO], [R_HI], THR, kind="lower")
            else:
                c = Certifier(DimerDeriv(bp), 1, method)
                out = c.run([D_LO], [D_HI], 0.0, kind="upper")
            results[prop][name][method] = out
            print(prop, name, method, out["status"], out["boxes"], f"{out['time']:.2f}s",
                  out["counterexample"])

# ---------- P3: trimer energy floor, 3-D box in distance space ----------
# one short bond r12 in [0.6,1.4], the other two distances in [1.2,4.0]
lo3, hi3 = [0.6, 1.2, 1.2], [1.4, 4.0, 4.0]
g = torch.stack(torch.meshgrid(*[torch.linspace(a, b, 81) for a, b in zip(lo3, hi3)],
                               indexing="ij"), -1).view(-1, 3)
ref = morse(g[:, 0]) + morse(g[:, 1]) + morse(g[:, 2])
THR3 = float(ref.min()) - 1.0
results["P3_trimer"] = {"box": [lo3, hi3], "threshold": THR3, "reference_min_on_grid": float(ref.min())}
for name, bp in models.items():
    results["P3_trimer"][name] = {}
    with torch.no_grad():
        eg = Trimer(bp, distances=True)(g).squeeze(1)
    results["P3_trimer"][name]["grid81^3_min"] = float(eg.min())
    for method in ["CROWN"]:
        c = Certifier(Trimer(bp, distances=True), 3, method)
        out = c.run(lo3, hi3, THR3, kind="lower", min_width=1e-4, max_boxes=400000)
        results["P3_trimer"][name][method] = out
        print("P3", name, method, out["status"], out["boxes"], f"{out['time']:.1f}s",
              f"cert frac {out['certified_frac']:.3f}", out["counterexample"])

json.dump(results, open("results.json", "w"), indent=1)

# ---------- figure ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
r = rr.squeeze(1).numpy()
with torch.no_grad():
    ref_d = morse(rr).squeeze(1).numpy()
for a, (lo, hi, ylim) in zip(ax, [(0.5, 4.8, (-3, 25)), (1.15, 1.30, (-2, 12))]):
    a.plot(r, ref_d, "k--", lw=1, label="reference (Morse)")
    for name, e in curves.items():
        a.plot(r, e, lw=1.2, label=name)
    sc = np.arange(R_LO, R_HI + 1e-9, 0.05)
    a.plot(sc, np.interp(sc, r, curves["A + planted fault"]), "o", ms=3, color="C2",
           label="0.05 A scan of faulty model")
    a.axvspan(R_LO, R_HI, color="0.9", zorder=0)
    a.set_xlim(lo, hi); a.set_ylim(*ylim); a.set_xlabel("r (A)"); a.set_ylabel("E (eV)")
ax[0].axvline(1.5, color="C1", ls=":", lw=1); ax[0].legend(fontsize=7)
ax[0].set_title("Dimer curves (grey: certified region)"); ax[1].set_title("Zoom: planted narrow hole")
plt.tight_layout(); plt.savefig("dimer_curves.png", dpi=150)
print("done")
