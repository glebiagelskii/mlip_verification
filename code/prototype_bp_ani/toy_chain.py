"""A fully controlled approximation chain for one water molecule, certified link by link.

  reference (closed-form flexible water)  ->  teacher BP network  ->  distilled student BP network

Configuration space: x = (r1, r2, theta), the molecule's three internal coordinates. Certified
box: r1, r2 in [0.87, 1.07] A, theta in [94.5, 114.5] deg. For each pair (A,B) we certify
|Delta_AB(x)| <= eps with Delta_AB(x) = [E_A(x) - E_A(x0)] - [E_B(x) - E_B(x0)] (relative
energies; x0 = reference equilibrium). Delta_SR = Delta_ST + Delta_TR exactly, so the chain
bound eps_ST + eps_TR can be compared with the direct certificate eps_SR.

Free-energy check: |F_A - F_B| <= sup|Delta_AB| for the configurational free energy restricted
to the box (classical, 300 K), computed by quadrature on a fine grid with the internal-coordinate
measure r1^2 r2^2 sin(theta), which is the same for all models.
"""
import math, json, time, warnings, torch, torch.nn as nn
warnings.filterwarnings("ignore")
from monomer import bab_eps
from certify import Certifier

torch.manual_seed(0)
RE, THE = 0.96, math.radians(104.5)
LO = torch.tensor([0.87, 0.87, math.radians(94.5)]); HI = torch.tensor([1.07, 1.07, math.radians(114.5)])


class Reference(nn.Module):
    """Morse O-H stretches + harmonic bend + stretch-stretch coupling (eV, A, rad)."""
    def forward(self, x):
        r1, r2, th = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        D, a = 5.0, 2.2
        m = D * (1 - torch.exp(-a * (r1 - RE))) ** 2 + D * (1 - torch.exp(-a * (r2 - RE))) ** 2
        return m + 0.5 * 4.0 * (th - THE) ** 2 + 0.5 * (r1 - RE) * (r2 - RE)


def G(r, mu, eta=8.0, rc=3.0):
    return torch.exp(-eta * (r - mu) ** 2) * (0.5 * torch.cos(math.pi * r / rc) + 0.5)


class BP(nn.Module):
    """Behler-Parrinello-style model: per-element tanh networks on radial descriptors, split by
    neighbour element. O sees G(r1)+G(r2); each H sees G_O(r_OH) and G_H(r_HH)."""
    def __init__(self, width, n=8):
        super().__init__()
        self.register_buffer("mu", torch.linspace(0.6, 2.2, n).view(1, -1))
        mk = lambda nin: nn.Sequential(nn.Linear(nin, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        self.netO, self.netH = mk(n), mk(2 * n)

    def forward(self, x):
        r1, r2, th = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        r12 = torch.sqrt(torch.relu(r1 * r1 + r2 * r2 - 2 * r1 * r2 * torch.cos(th) - 1.0) + 1.0)   # true >= 1.28 A
        g1, g2, g12 = G(r1, self.mu), G(r2, self.mu), G(r12, self.mu)
        return self.netO(g1 + g2) + self.netH(torch.cat([g1, g12], 1)) + self.netH(torch.cat([g2, g12], 1))


class Delta(nn.Module):
    def __init__(self, A, B, x0):
        super().__init__(); self.A, self.B = A, B
        with torch.no_grad(): self.register_buffer("c", (A(x0) - B(x0)).view(1, 1))
    def forward(self, x): return self.A(x) - self.B(x) - self.c


def sample(n, pad=0.03):
    lo, hi = LO - torch.tensor([pad, pad, math.radians(3)]), HI + torch.tensor([pad, pad, math.radians(3)])
    return lo + torch.rand(n, 3) * (hi - lo)


def fit(model, target, steps=8000, n=20000, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    x = sample(n)
    with torch.no_grad(): y = target(x)
    for it in range(steps):
        opt.zero_grad(); loss = ((model(x) - y) ** 2).mean(); loss.backward(); opt.step(); sch.step()
    xt = sample(20000)
    with torch.no_grad(): rmse = float(((model(xt) - target(xt)) ** 2).mean().sqrt())
    return rmse


def free_energy(E, T=300.0, n=81):
    kT = 8.617333e-5 * T
    g = torch.stack(torch.meshgrid(*[torch.linspace(float(a), float(b), n) for a, b in zip(LO, HI)], indexing="ij"), -1).view(-1, 3)
    w = g[:, 0] ** 2 * g[:, 1] ** 2 * torch.sin(g[:, 2])
    with torch.no_grad(): e = E(g).view(-1).double()
    return -kT * torch.log((w.double() * torch.exp(-(e - e.min()) / kT)).sum()) + e.min()


if __name__ == "__main__":
    ref = Reference()
    teacher, student = BP(32), BP(8)
    t0 = time.time()
    out = {"teacher_rmse_vs_ref_eV": fit(teacher, ref), "student_rmse_vs_teacher_eV": fit(student, teacher),
           "params_teacher": sum(p.numel() for p in teacher.parameters()),
           "params_student": sum(p.numel() for p in student.parameters()), "train_seconds": round(time.time() - t0, 1)}
    for p in list(teacher.parameters()) + list(student.parameters()): p.requires_grad_(False)
    print(out, flush=True)
    x0 = torch.tensor([[RE, RE, THE]])
    dense = torch.stack(torch.meshgrid(*[torch.linspace(float(a), float(b), 61) for a, b in zip(LO, HI)], indexing="ij"), -1).view(-1, 3)
    pairs = {"teacher_vs_ref": (teacher, ref), "student_vs_teacher": (student, teacher), "student_vs_ref": (student, ref)}
    for name, (A, B) in pairs.items():
        D = Delta(A, B, x0).eval()
        with torch.no_grad(): dmax = float(D(dense).abs().max())
        for meth in ["CROWN"]:
            res = bab_eps(Certifier(D, 3, meth), D, LO, HI, HI - LO, rel_slack=0.10, abs_slack=1e-4, batch=256, max_boxes=60000, min_rel=1e-4)
            res["eps_dense_61cubed"] = dmax
            # free energies relative to each model's value at x0 (same convention as Delta)
            with torch.no_grad(): sA, sB = float(A(x0)), float(B(x0))
            dF = float((free_energy(A) - sA) - (free_energy(B) - sB))
            res["free_energy_difference_eV"] = dF; res["free_energy_bound_holds"] = abs(dF) <= res["eps_cert"]
            out[f"{name}/{meth}"] = res
            print(name, meth, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items() if k != "loosest_box"}), flush=True)
    a, b, c = out["teacher_vs_ref/CROWN"]["eps_cert"], out["student_vs_teacher/CROWN"]["eps_cert"], out["student_vs_ref/CROWN"]["eps_cert"]
    out["chain_bound_eps_TR_plus_eps_ST"] = a + b; out["direct_eps_SR"] = c
    print("chain bound", a + b, " direct", c)
    torch.save({"teacher": teacher.state_dict(), "student": student.state_dict()}, "toy_chain_models.pt")
    json.dump(out, open("toy_chain.json", "w"), indent=1, default=str)
