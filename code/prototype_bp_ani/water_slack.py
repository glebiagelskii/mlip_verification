import torch, warnings, time; warnings.filterwarnings("ignore")
from ani_water import Water1D
from certify import Certifier
D = Water1D(deriv=True)
for meth in ["CROWN-IBP", "CROWN"]:
    c = Certifier(D, 1, meth)
    for x0 in [0.58, 0.70]:
        for w in [2e-4, 5e-5]:
            L = torch.tensor([[x0]]); H = L + w
            with torch.no_grad(): true = D(torch.linspace(x0, x0 + w, 50).view(-1, 1)).max()
            t = time.time(); lb, ub = c.bounds(L, H)
            print(f"{meth:9s} r={x0} w={w:.0e}: ub={ub.item():9.2f}  true max={true.item():8.2f}  ({time.time()-t:.2f}s)", flush=True)
            if meth == "CROWN" and w == 5e-5: break
