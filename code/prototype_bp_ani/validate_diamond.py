import torch, warnings, time; warnings.filterwarnings("ignore")
from torchani.arch import simple_ani
from torchani.models import SYMBOLS_2X_ZNUM_ORDER
from ani_dimer import ani2x
from diamond import DiamondANI, torchani_diamond
m2 = simple_ani(lot="wb97x-631gd", symbols=SYMBOLS_2X_ZNUM_ORDER, ensemble_size=8, dispersion=False,
                repulsion=True, strategy="pyaev", neighborlist="all_pairs", periodic_table_index=True)
m2.load_state_dict(torch.load("ani2xr.pt", map_location="cpu", weights_only=True)); m2.eval()
S_MIN = 0.5
for name, m in [("ANI-2x", ani2x()), ("ANI-2xr", m2)]:
    D = DiamondANI(m, S_MIN); print(name, D.info)
    s = torch.tensor([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]).view(-1, 1)
    with torch.no_grad(): e = D(s)
    t = time.time(); ref = torchani_diamond(m, s); 
    off = (e - ref)
    print("  E - E_torchani per atom (eV):", [round(x, 5) for x in off.view(-1).tolist()], f"({time.time()-t:.0f}s ref)")
    ss = torch.linspace(0.5, 1.2, 50).view(-1, 1).requires_grad_(True)
    g = torch.autograd.grad(DiamondANI(m, S_MIN)(ss).sum(), ss)[0]
    with torch.no_grad(): dd = DiamondANI(m, S_MIN, deriv=True)(ss.detach())
    print("  max|dE/ds - autograd|:", (dd - g).abs().max().item(), " max|g|:", g.abs().max().item())
