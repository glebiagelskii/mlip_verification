"""Patch the teacher's short-range hole by fine-tuning, keeping the weight change small.

Hole: one first-shell neighbour pushed in along its bond; the teacher (trained on |u| <= 0.25 A per component,
i.e. bonds >= 1.92 A) softens below ~1.9 A and turns attractive below ~1.27 A.
Patch data: neighbour 0 along its bond at r in [R_LO, R_HI] plus small displacements (+-0.05 A) of every
neighbour, SW labels. Replay: the original training distribution. Anchor: mu * ||theta - theta_0||^2.
"""
import copy, torch
from crystal import SW, BPAtom, R0, NNB
from crystal_train import make_data, sample

R_LO, R_HI = 1.15, 1.95
RHAT = R0[0] / R0[0].norm(); RB = float(R0[0].norm())


def patch_configs(n, g):
    u = (torch.rand(n, NNB, 3, generator=g) * 2 - 1) * 0.05
    r = R_LO + (R_HI - R_LO) * torch.rand(n, generator=g)
    u[:, 0] += (r - RB).view(-1, 1) * RHAT
    return u.view(n, -1)


def bond_path(rs, nd=1):
    """Inputs for the 1-D path: neighbour 0 at distance r along its bond, everything else on its site."""
    u = torch.zeros(len(rs), 3 * nd); u[:, :3] = (rs - RB).view(-1, 1) * RHAT; return u


def finetune(teacher, steps=3000, lr=1e-3, bs=2048, w_patch=0.05, mu=1e-2, n_patch=20000, seed=0,
             self_distil=False, clip=None, thermal=0.0):
    """self_distil: replay targets are the original teacher's own predictions (penalises any change on the
    replay set directly) instead of SW. thermal > 0: replay inputs are a 50/50 mix of the original training
    distribution and small displacements (+-thermal A) around the lattice."""
    g = torch.Generator().manual_seed(seed)
    ref, X, Y, _, _ = make_data(0)
    if thermal:
        Xt = (torch.rand(len(X) // 2, X.shape[1], generator=g) * 2 - 1) * thermal
        X = torch.cat([X[: len(X) // 2], Xt])
        with torch.no_grad(): Y = ref(X)
    if self_distil:
        with torch.no_grad(): Y = torch.cat([teacher(c) for c in X.split(8192)])
    Xp = patch_configs(n_patch, g)
    with torch.no_grad(): Yp = ref(Xp)
    m = copy.deepcopy(teacher)
    for p in m.parameters(): p.requires_grad_(True)
    theta0 = [p.detach().clone() for p in m.net.parameters()]
    opt = torch.optim.Adam(m.net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    torch.manual_seed(seed)
    for it in range(steps):
        i = torch.randint(0, len(X), (bs,)); j = torch.randint(0, len(Xp), (bs // 4,))
        opt.zero_grad()
        loss = ((m(X[i]) - Y[i]) ** 2).mean() + w_patch * ((m(Xp[j]) - Yp[j]) ** 2).mean()
        if mu: loss = loss + mu * sum(((p - q) ** 2).sum() for p, q in zip(m.net.parameters(), theta0))
        loss.backward()
        if clip: torch.nn.utils.clip_grad_norm_(m.net.parameters(), clip)
        opt.step(); sch.step()
    for p in m.parameters(): p.requires_grad_(False)
    return m.eval()


def weight_change(a, b):
    num = sum(float(((p - q) ** 2).sum()) for p, q in zip(a.net.parameters(), b.net.parameters())) ** 0.5
    den = sum(float((q ** 2).sum()) for q in b.net.parameters()) ** 0.5
    return num / den
