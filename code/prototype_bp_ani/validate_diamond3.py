import torch, warnings, time; warnings.filterwarnings("ignore")
from ani_dimer import ani2x
from diamond import torchani_diamond
m = ani2x(); s = torch.tensor([[0.5]])
for nc in [2, 3, 4]:
    t = time.time(); print(nc, torchani_diamond(m, s, ncell=nc).item(), f"{time.time()-t:.0f}s", flush=True)
