"""Feasibility of certification in AEV space (~128 active dimensions for water).

Teacher/student stand-in: two members of the ANI-2x ensemble. They share the AEV exactly and
are genuinely different networks. Certified: |NN_a(x) - NN_b(x)| <= eps (eV per atom) for
every AEV x in a region built from AEVs recorded in liquid-water MD (water_aevs.npz).

Regions (all contain every recorded AEV):
  axis    one axis-aligned box over the active AEV components
  pca     one box in principal-component coordinates (x = mu + P z, z in a box; exact rotation)
  pcaK    K-means in PC space, one PC-aligned box per cluster (union covers the data)
For each: eps_cert (sound), max |diff| on the data, max |diff| at random points inside the
boxes (a lower bound on the true sup over the region), boxes and time.
"""
import os, sys, time, json, warnings, numpy as np, torch, torch.nn as nn
os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1"); warnings.filterwarnings("ignore")
from sklearn.cluster import KMeans
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm
from ani_dimer import ani2x, HARTREE_EV


def celu(x):
    # CELU(alpha=0.1) = relu(x) + 0.1 (exp(-relu(-x)/0.1) - 1). The extra outer relu makes the
    # exponent provably <= 0 for the bound engine too (it is <= 0 exactly), so exp cannot overflow.
    return torch.relu(x) + 0.1 * (torch.exp(-torch.relu(torch.relu(-x) / 0.1)) - 1.0)


class PairDiff(nn.Module):
    """(NN_a - NN_b)(mu + z @ P) in eV, P maps reduced coordinates to the full 1008-dim AEV."""
    def __init__(self, net_a, net_b, P_full, mu_full):
        super().__init__()
        self.a, self.b = net_a, net_b
        self.lift = nn.Linear(P_full.shape[0], P_full.shape[1])       # x = mu + z @ P
        self.lift.weight.data = P_full.T.contiguous().clone(); self.lift.bias.data = mu_full.clone()
        self.register_buffer("c", torch.zeros(1, 1))                  # constant per-atom offset
        for p in self.parameters(): p.requires_grad_(False)

    @staticmethod
    def run(net, x):
        h = x
        for L in net.layers: h = celu(L(h))
        return net.final_layer(h)

    def forward(self, z):
        x = self.lift(z)
        return (self.run(self.a, x) - self.run(self.b, x)) * HARTREE_EV - self.c


def certify_boxes(model, lo, hi, method="CROWN", batch=64):
    bm = BoundedModule(model, lo[:1].clone(), verbose=False, bound_opts={"optimize_bound_args": {"iteration": 20}})
    out = []
    for i in range(0, len(lo), batch):
        L, H = lo[i:i + batch], hi[i:i + batch]
        x = BoundedTensor((L + H) / 2, PerturbationLpNorm(norm=float("inf"), x_L=L, x_U=H))
        lb, ub = bm.compute_bounds(x=(x,), method=method)
        out.append(torch.maximum(ub, -lb).view(-1).detach())
    return torch.cat(out)


def run(element, ma=0, mb=1, Ks=(16, 128, 1024), methods=("CROWN",), n_rand=64, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    X = np.load("water_aevs.npz")[element].astype(np.float32)
    active = np.where(np.abs(X).max(0) > 0)[0]; Xa = X[:, active]; d = len(active)
    m = ani2x(); mem = m.potentials.nnp.neural_networks.members
    na, nb = mem[ma].atomics[element], mem[mb].atomics[element]
    res = {"element": element, "samples": len(X), "active_dims": int(d)}
    # data-level differences
    full = torch.tensor(X)
    with torch.no_grad():
        data_diff = (PairDiff.run(na, full) - PairDiff.run(nb, full)).abs().view(-1) * HARTREE_EV
    with torch.no_grad():
        raw = (PairDiff.run(na, full) - PairDiff.run(nb, full)).view(-1) * HARTREE_EV
    c = float(raw.mean()); data_diff = (raw - c).abs()
    res["constant_offset_eV"] = c
    res["max_diff_on_data_eV"] = float(data_diff.max()); res["rms_diff_on_data_eV"] = float(((raw - c) ** 2).mean().sqrt())
    mu = Xa.mean(0); U, S, Vt = np.linalg.svd(Xa - mu, full_matrices=False)
    Z = (Xa - mu) @ Vt.T
    regions = {}
    # axis box: z = active coordinates, mu = 0
    P_axis = np.zeros((d, X.shape[1]), np.float32); P_axis[np.arange(d), active] = 1.0
    regions["axis"] = (P_axis, np.zeros(X.shape[1], np.float32), Xa.min(0, keepdims=True), Xa.max(0, keepdims=True))
    # pca box(es): x = mu + z @ Vt (rotation, all components kept)
    P_pca = np.zeros((Vt.shape[0], X.shape[1]), np.float32); P_pca[:, active] = Vt
    mu_full = np.zeros(X.shape[1], np.float32); mu_full[active] = mu
    regions["pca"] = (P_pca, mu_full, Z.min(0, keepdims=True), Z.max(0, keepdims=True))
    for K in Ks:
        lab = KMeans(n_clusters=K, n_init=1, random_state=seed).fit_predict(Z)
        lo = np.stack([Z[lab == k].min(0) for k in range(K)]); hi = np.stack([Z[lab == k].max(0) for k in range(K)])
        regions[f"pca{K}"] = (P_pca, mu_full, lo, hi)
    for name, (P, mf, lo, hi) in regions.items():
        model = PairDiff(na, nb, torch.tensor(P), torch.tensor(mf)); model.c.fill_(c)
        lo_t, hi_t = torch.tensor(lo, dtype=torch.float32), torch.tensor(hi, dtype=torch.float32)
        # random points inside the region (lower bound on the true sup over it)
        idx = torch.randint(0, len(lo_t), (n_rand * len(lo_t) if len(lo_t) < 64 else 64 * n_rand,))
        zr = lo_t[idx] + torch.rand(len(idx), lo_t.shape[1]) * (hi_t - lo_t)[idx]
        with torch.no_grad():
            rand_max = float(model(zr).abs().max())
        for meth in methods:
            t0 = time.time()
            try:
                b = certify_boxes(model, lo_t, hi_t, meth)
                eps = float(b.max()); med = float(b.median())
            except Exception as ex:
                eps, med = float("nan"), float("nan"); print("  fail", name, meth, type(ex).__name__, str(ex)[:120])
            res[f"{name}/{meth}"] = dict(boxes=len(lo_t), eps_cert_eV=eps, median_box_bound_eV=med,
                                         max_at_random_points_eV=rand_max, seconds=round(time.time() - t0, 2))
            print(element, name, meth, json.dumps(res[f"{name}/{meth}"]), flush=True)
    return res


if __name__ == "__main__":
    methods = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("CROWN",)
    out = {e: run(e, methods=methods) for e in ("O", "H")}
    json.dump(out, open("aev_space.json", "w"), indent=1)
    for e, r in out.items():
        print(e, "samples", r["samples"], "active dims", r["active_dims"], "max diff on data (eV)", round(r["max_diff_on_data_eV"], 4))
