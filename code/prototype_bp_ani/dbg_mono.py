import torch, math, warnings; warnings.filterwarnings("ignore")
from ani_dimer import ani2x
from monomer import Monomer, Delta
from certify import Certifier
m = ani2x(); T = Monomer(m, list(range(8))); x0 = torch.tensor([[0.964, 0.964, 1.81689]])
D = Delta(T, Monomer(m, [0]), x0).eval()
for meth in ["CROWN-IBP", "IBP"]:
    c = Certifier(D, 3, meth)
    for ctr in [[0.964, 0.964, 1.817], [0.88, 1.06, math.radians(95)]]:
        for w in [1e-1, 1e-2, 1e-3, 1e-4]:
            C = torch.tensor([ctr]); L = C - w / 2; H = C + w / 2
            lb, ub = c.bounds(L, H)
            print(meth, ctr[:2], f"w={w:.0e}", f"[{lb.item():.4g}, {ub.item():.4g}]")
