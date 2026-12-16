"""Training for the crystal toy, with an optional certifiability penalty.

Data: SW energies of the central atom with all 28 neighbours displaced uniformly in [-0.25, 0.25] A per
component (84-D), as in the original run. Feature normalisation (fmu, fsd) from the training features.

Penalty (lam > 0): the absolute path norm P = sum_f (|W3| |W2| |W1|)_f / fsd_f, the sensitivity bound
of the network on raw descriptors that a linear relaxation sees when it cannot use cancellation between
weights. CROWN's slack on a box scales with P, while the true sensitivity is |W3 D2 W2 D1 W1|; penalising
P pushes the network to represent the same function without large cancelling weights.
"""
import torch
from crystal import SW, BPAtom, NNB

DMAX = 0.25


def sample(n, g=None): return (torch.rand(n, 3 * NNB, generator=g) * 2 - 1) * DMAX


def make_data(seed=0, n=60000):
    g = torch.Generator().manual_seed(seed)
    ref = SW(NNB); X = sample(n, g)
    with torch.no_grad(): Y = ref(X)
    tmp = BPAtom(NNB, 8)
    with torch.no_grad(): F = tmp.features(X)
    return ref, X, Y, F.mean(0, keepdim=True), F.std(0, keepdim=True) + 1e-8


def path_norm(m):
    W1, W2, W3 = m.net[0].weight, m.net[2].weight, m.net[4].weight
    return ((W3.abs() @ W2.abs() @ W1.abs()) / m.fsd).sum()


def train(model, X, Y, steps=6000, lr=3e-3, bs=4096, lam=0.0, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    ym = Y.mean()
    for it in range(steps):
        i = torch.randint(0, len(X), (bs,))
        opt.zero_grad()
        loss = ((model(X[i]) - (Y[i] - ym)) ** 2).mean()
        if lam: loss = loss + lam * path_norm(model)
        loss.backward(); opt.step(); sch.step()
    with torch.no_grad(): model.net[-1].bias += ym
    for p in model.parameters(): p.requires_grad_(False)
    return model.eval()
