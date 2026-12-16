import torch, warnings; warnings.filterwarnings("ignore")
from torchani.arch import simple_ani
from torchani.models import SYMBOLS_2X_ZNUM_ORDER
from ani_dimer import ani2x
from diamond import DiamondANI, torchani_diamond
m2 = simple_ani(lot="wb97x-631gd", symbols=SYMBOLS_2X_ZNUM_ORDER, ensemble_size=8, dispersion=False,
                repulsion=True, strategy="pyaev", neighborlist="all_pairs", periodic_table_index=True)
m2.load_state_dict(torch.load("ani2xr.pt", map_location="cpu", weights_only=True)); m2.eval()
for name, m, off in [("ANI-2x", ani2x(), 1036.46399), ("ANI-2xr", m2, 1029.51111)]:
    s = torch.tensor([0.5, 0.55, 1.0]).view(-1, 1)
    with torch.no_grad(): e = DiamondANI(m, 0.5)(s)
    for nc in [3, 6]:
        ref = torchani_diamond(m, s, ncell=nc)
        print(name, f"ncell={nc}", [round(x, 4) for x in (e - ref - off).view(-1).tolist()])
