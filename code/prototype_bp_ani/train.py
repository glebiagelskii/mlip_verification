"""Train small BP models on a pairwise-Morse reference (dimers + trimers).

Model A ('dense'):  training distances down to 1.0 A (repulsive wall sampled).
Model B ('sparse'): training distances only >= 1.5 A (wall unsampled, typical of
                    near-equilibrium datasets) -> extrapolation below 1.5 A.
"""
import math, sys, torch
from bp_model import BP, Dimer, Trimer, morse

torch.manual_seed(0)


def trimer_ref(x):
    r12, r13, th = x[:, 0], x[:, 1], x[:, 2]
    r23 = torch.sqrt(r12**2 + r13**2 - 2 * r12 * r13 * torch.cos(th))
    return (morse(r12) + morse(r13) + morse(r23)).unsqueeze(1), r23


def make_data(rmin, n_dim=400, n_tri=3000):
    r = torch.linspace(rmin, 4.8, n_dim).unsqueeze(1)
    xs = []
    while sum(len(a) for a in xs) < n_tri:
        x = torch.stack([torch.rand(4000) * (4.5 - rmin) + rmin,
                         torch.rand(4000) * (4.5 - rmin) + rmin,
                         torch.rand(4000) * math.pi], 1)
        _, r23 = trimer_ref(x)
        xs.append(x[(r23 >= rmin) & (r23 <= 4.8)])
    x = torch.cat(xs)[:n_tri]
    return r, morse(r), x, trimer_ref(x)[0]


def train(rmin, steps=6000, tag="A"):
    bp = BP()
    dim, tri = Dimer(bp), Trimer(bp)
    r, er, x, ex = make_data(rmin)
    opt = torch.optim.Adam(bp.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    # down-weight very high energies so the fit is not dominated by the wall
    wr = 1.0 / (1.0 + er.abs()); wx = 1.0 / (1.0 + ex.abs())
    for it in range(steps):
        opt.zero_grad()
        loss = (wr * (dim(r) - er) ** 2).mean() + (wx * (tri(x) - ex) ** 2).mean()
        loss.backward(); opt.step(); sched.step()
        if it % 1500 == 0 or it == steps - 1:
            with torch.no_grad():
                rmse_d = ((dim(r) - er) ** 2).mean().sqrt().item()
                rmse_t = ((tri(x) - ex) ** 2).mean().sqrt().item()
            print(f"[{tag}] it {it:5d} loss {loss.item():.4e}  dimer RMSE {rmse_d:.3f} eV  trimer RMSE {rmse_t:.3f} eV")
    torch.save(bp.state_dict(), f"bp_{tag}.pt")
    return bp


if __name__ == "__main__":
    train(1.0, tag="A")
    train(1.5, tag="B")
