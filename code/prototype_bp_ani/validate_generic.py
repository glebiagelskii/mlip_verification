import torch, warnings; warnings.filterwarnings("ignore")
from torchani.arch import simple_ani
from torchani.models import SYMBOLS_2X_ZNUM_ORDER
from ani_dimer import ani2x
from ani_water_generic import WaterGeneric, torchani_water_model
torch.manual_seed(0)
rnd = simple_ani(lot="wb97x-631gd", symbols=SYMBOLS_2X_ZNUM_ORDER, ensemble_size=8, dispersion=False,
                 repulsion=True, strategy="pyaev", neighborlist="all_pairs", periodic_table_index=True).eval()
for name, m in [("ANI-2x (real weights)", ani2x()), ("ANI-2xr arch (random weights)", rnd)]:
    r = torch.linspace(0.25, 2.0, 300).unsqueeze(1)
    with torch.no_grad(): e = WaterGeneric(m)(r)
    ref = torchani_water_model(m, r); off = (e - ref).mean()
    rr = r.clone().requires_grad_(True); g = torch.autograd.grad(WaterGeneric(m)(rr).sum(), rr)[0]
    with torch.no_grad(): d = WaterGeneric(m, deriv=True)(r)
    print(f"{name}: max|E-E_torchani-offset| = {(e-ref-off).abs().max().item():.2e} eV ; "
          f"max|dE/dr - autograd| = {(d-g).abs().max().item():.2e} eV/A (|g|max {g.abs().max().item():.1f})")
