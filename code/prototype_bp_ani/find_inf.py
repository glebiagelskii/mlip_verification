import torch, warnings; warnings.filterwarnings("ignore")
import erf_bound
from torchani.arch import simple_ani
from torchani.models import SYMBOLS_2X_ZNUM_ORDER
from ani_water_generic import WaterGeneric
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm
m = simple_ani(lot="wb97x-631gd", symbols=SYMBOLS_2X_ZNUM_ORDER, ensemble_size=8, dispersion=False,
               repulsion=True, strategy="pyaev", neighborlist="all_pairs", periodic_table_index=True)
m.load_state_dict(torch.load("ani2xr.pt", map_location="cpu", weights_only=True)); m.eval()
bm = BoundedModule(WaterGeneric(m, deriv=True), torch.tensor([[0.5]]), verbose=False)
for lo, hi in [(0.05, 0.86), (0.05, 0.455), (0.455, 0.86), (0.05, 0.1)]:
    L = torch.tensor([[lo]]); H = torch.tensor([[hi]])
    x = BoundedTensor(L, PerturbationLpNorm(norm=float("inf"), x_L=L, x_U=H))
    lb, ub = bm.compute_bounds(x=(x,), method="IBP")
    bad = [(n.name, type(n).__name__, [i.name for i in n.inputs]) for n in bm.nodes()
           if hasattr(n, "lower") and n.lower is not None and not (torch.isfinite(n.lower).all() and torch.isfinite(n.upper).all())]
    print(f"[{lo},{hi}] out=({lb.item():.3g},{ub.item():.3g})  n_inf_nodes={len(bad)}  first={bad[:3]}")
