import torch, math, time, warnings; warnings.filterwarnings("ignore")
from ani_dimer import ani2x
from monomer import Monomer, Delta
from certify import Certifier
m = ani2x(); T = Monomer(m, list(range(8))); x0 = torch.tensor([[0.964, 0.964, 1.81689]])
D = Delta(T, Monomer(m, [0]), x0).eval()
c = Certifier(D, 3, "CROWN")
for w in [1e-1, 3e-2, 1e-2, 1e-3]:
    C = torch.tensor([[0.964, 0.964, 1.817]]); L = C - w / 2; H = C + w / 2
    t = time.time(); lb, ub = c.bounds(L, H)
    print(f"CROWN w={w:.0e}  [{lb.item():.4g}, {ub.item():.4g}]  {time.time()-t:.1f}s", flush=True)
