import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
d = json.load(open("toy_chain.json"))
names = [("teacher_vs_ref", "teacher vs reference"), ("student_vs_teacher", "student vs teacher"), ("student_vs_ref", "student vs reference")]
cert = [d[f"{k}/CROWN"]["eps_cert"] * 1000 for k, _ in names]
true = [d[f"{k}/CROWN"]["eps_dense_61cubed"] * 1000 for k, _ in names]
dF = [abs(d[f"{k}/CROWN"]["free_energy_difference_eV"]) * 1000 for k, _ in names]
x = np.arange(3); w = 0.26
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.bar(x - w, true, w, label="true max |Δ| (dense 61³ grid)", color="0.6")
ax.bar(x, cert, w, label="certified ε (CROWN + branch-and-bound)", color="C0")
ax.bar(x + w, dF, w, label="|ΔF| actual (300 K), must be ≤ ε", color="C2")
ax.hlines(d["chain_bound_eps_TR_plus_eps_ST"] * 1000, 1.6, 2.4, colors="C3", linestyles="--", label="chain bound ε_TR + ε_ST")
for i, c in enumerate(cert): ax.text(i, c + 1, f"{c:.1f}", ha="center", fontsize=8)
ax.set_xticks(x, [n for _, n in names]); ax.set_ylabel("meV (relative energies)")
ax.set_title("Certified approximation chain for one water molecule\n(full 3-D box: r₁, r₂ ∈ [0.87, 1.07] Å, θ ∈ [94.5°, 114.5°])", fontsize=10)
ax.legend(fontsize=7, loc="upper left"); plt.tight_layout(); plt.savefig("toy_chain.png", dpi=150)
