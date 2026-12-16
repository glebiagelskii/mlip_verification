"""Certifiability-aware fine-tuning of the silicon NEP (network weights only; descriptors frozen).

loss = compressed-region fit (relative error to NEP + ZBL wall)
     + 1e-3 * replay MSE (meV^2) on thermal configurations (targets: original NEP)
     + lam_dz * mean squared hidden pre-activation shift on thermal configurations (units of 0.01)
     + mu * relative L2 anchor on W0 (nep.txt parameterisation) and w1
"""
import os, sys, math, copy
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.environ["CS_WORKDIR"]
sys.path[:0] = [f"{W}/.cache/vendor", HERE, f"{W}/.cache/crown_mlip"]
from nep_torch import NEP1, read_nep
from crystal import R0 as R0_
torch.set_default_dtype(torch.float64)
R0 = R0_.double(); T = NEP1(f"{HERE}/Si_2022_NEP4_3body.txt"); rhat = R0[0] / R0[0].norm()
qs = read_nep(f"{HERE}/Si_2022_NEP4_3body.txt")[1]["q_scaler"]
Dd = torch.load(f"{HERE}/patch_data.pt"); qc, yc, qt, yt, qw, yw, q0 = [Dd[k] for k in ("qc", "yc", "qt", "yt", "qw", "yw", "q0")]
rs = torch.linspace(0.8, 2.4, 1601); Vp = R0[None].repeat(len(rs), 1, 1); Vp[:, 0] = rs[:, None] * rhat
with torch.no_grad(): qp = T.descriptors(Vp); zt0 = T.lin0(qt); zw0 = T.lin0(qw)
W00 = T.lin0.weight / qs.view(1, -1)


def net(l0, l1, q): return l1(torch.tanh(l0(q))).view(-1)


def finetune(mu, lam_dz, steps=8000, lr=3e-4, seed=0):
    l0, l1 = copy.deepcopy(T.lin0), copy.deepcopy(T.lin1); P = list(l0.parameters()) + list(l1.parameters())
    for p in P: p.requires_grad_(True)
    opt = torch.optim.Adam(P, lr=lr); gg = torch.Generator().manual_seed(seed)
    for s in range(steps):
        ic = torch.randint(len(qc), (512,), generator=gg); it = torch.randint(len(qt), (512,), generator=gg); iw = torch.randint(len(qw), (256,), generator=gg)
        e0 = net(l0, l1, q0)
        Lc = ((((net(l0, l1, qc[ic]) - e0) - yc[ic]) / (1 + yc[ic].abs())) ** 2).mean()
        Lr = (torch.cat([net(l0, l1, qt[it]) - e0 - yt[it], net(l0, l1, qw[iw]) - e0 - yw[iw]]) ** 2).mean() / 1e-6
        Ldz = ((l0(qt[it]) - zt0[it]) ** 2).mean() / 1e-4 + ((l0(qw[iw]) - zw0[iw]) ** 2).mean() / 1e-4
        La = ((l0.weight / qs.view(1, -1) - W00) ** 2).sum() / (W00 ** 2).sum() * 1e4 + ((l1.weight - T.lin1.weight) ** 2).sum() / (T.lin1.weight ** 2).sum() * 1e4
        loss = Lc + 1e-3 * Lr + lam_dz * Ldz + mu * La
        opt.zero_grad(); loss.backward(); opt.step()
    for p in P: p.requires_grad_(False)
    return l0, l1


def summary(l0, l1):
    with torch.no_grad():
        e = net(l0, l1, qp) - net(l0, l1, q0); de = torch.diff(e); bad = torch.nonzero((de > 0) & (rs[:-1] < 2.1)).view(-1)
        turn = float(rs[bad.max() + 1]) if len(bad) else None
        dz = l0(qt) - zt0; dt = (net(l0, l1, qt) - net(l0, l1, q0)) - (net(T.lin0, T.lin1, qt) - net(T.lin0, T.lin1, q0))
    rW = float((l0.weight / qs.view(1, -1) - W00).norm() / W00.norm())
    rw1 = float((l1.weight - T.lin1.weight).norm() / T.lin1.weight.norm())
    return dict(W0_change_pct=rW * 100, w1_change_pct=rw1 * 100, turnover_A=turn,
                E_at_1p2_eV=float(e[int(torch.argmin((rs - 1.2).abs()))]), E_at_1p35_eV=float(e[int(torch.argmin((rs - 1.353).abs()))]),
                thermal_dz_rms=float(dz.pow(2).mean().sqrt()), thermal_dz_max=float(dz.abs().max()),
                thermal_dE_rms_meV=float(dt.pow(2).mean().sqrt()) * 1e3, thermal_dE_max_meV=float(dt.abs().max()) * 1e3)
