"""Local certificates in AEV space: small PC-aligned boxes around recorded AEVs.

For half-width f * std_k on each principal component k: the certified bound on
|NN_a - NN_b - c| (eV/atom) over boxes around training AEVs, and the fraction of *held-out*
AEVs (other half of the MD) that fall inside the union of those boxes, i.e. would be covered
by the certificate at run time. Element O, ensemble members 0 vs 1.
"""
import json, time, warnings, numpy as np, torch
warnings.filterwarnings("ignore")
from aev_space import PairDiff, certify_boxes
from ani_dimer import ani2x, HARTREE_EV

torch.manual_seed(0); np.random.seed(0)
X = np.load("water_aevs.npz")["O"].astype(np.float32)
active = np.where(np.abs(X).max(0) > 0)[0]; Xa = X[:, active]
# frames are stored in time order, 64 O atoms per frame: split by time (first vs second half)
n = len(Xa) // 2; train, test = Xa[:n], Xa[n:]
mu = train.mean(0); _, S, Vt = np.linalg.svd(train - mu, full_matrices=False)
Ztr, Zte = (train - mu) @ Vt.T, (test - mu) @ Vt.T
std = Ztr.std(0) + 1e-12
mem = ani2x().potentials.nnp.neural_networks.members
na, nb = mem[0].atomics["O"], mem[1].atomics["O"]
P = np.zeros((Vt.shape[0], 1008), np.float32); P[:, active] = Vt
mf = np.zeros(1008, np.float32); mf[active] = mu
model = PairDiff(na, nb, torch.tensor(P), torch.tensor(mf))
with torch.no_grad():
    raw = model(torch.tensor(Ztr)).view(-1)
model.c.fill_(float(raw.mean()))
with torch.no_grad():
    true_max = float(model(torch.tensor(np.concatenate([Ztr, Zte]))).abs().max())
Ztr_t, Zte_t, std_t = torch.tensor(Ztr), torch.tensor(Zte), torch.tensor(std)
sel = torch.randperm(len(Ztr))[:512]
out = {"true_max_on_data_eV": true_max}
for f in [0.01, 0.03, 0.1, 0.3, 1.0]:
    hw = torch.tensor(f * std, dtype=torch.float32)
    lo, hi = Ztr_t[sel] - hw, Ztr_t[sel] + hw
    t0 = time.time(); b = certify_boxes(model, lo, hi, "CROWN"); dt = time.time() - t0
    # coverage: fraction of held-out points inside some training box (scaled inf-norm <= f)
    cov = 0
    for i in range(0, len(Zte_t), 512):
        q = Zte_t[i:i + 512]
        dmin = torch.full((len(q),), float("inf"))
        for j in range(0, len(Ztr_t), 2048):
            d = ((q[:, None, :] - Ztr_t[None, j:j + 2048, :]).abs() / std_t).amax(-1)
            dmin = torch.minimum(dmin, d.min(1).values)
        cov += int((dmin <= f).sum())
    out[f] = dict(median_bound_eV=float(b.median()), max_bound_eV=float(b.max()),
                  ms_per_box=round(1000 * dt / len(lo), 1), heldout_coverage=cov / len(Zte_t))
    print(f, json.dumps(out[f]), flush=True)
json.dump(out, open("aev_local.json", "w"), indent=1)
print("true max |diff - c| on all data:", true_max)
