import torch, warnings, itertools, numpy as np; warnings.filterwarnings("ignore")
import torchani
from diamond import DiamondANI, A0
from ani_dimer import HARTREE_EV
m = torchani.models.ANI2x(periodic_table_index=True).eval()
def ref(m, si, dtype, nc=2):
    basis = np.array([[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0],[.25,.25,.25],[.25,.75,.75],[.75,.25,.75],[.75,.75,.25]])
    pos = np.concatenate([basis + np.array(ijk) for ijk in itertools.product(range(nc), repeat=3)]) * A0 * si
    c = torch.tensor(pos, dtype=dtype).unsqueeze(0); sp = torch.full((1, len(pos)), 6)
    with torch.no_grad():
        return float(m((sp, c), cell=(torch.eye(3) * A0 * nc * si).to(dtype), pbc=torch.tensor([True]*3)).energies) / len(pos) * HARTREE_EV
out = {}
for dt in [torch.float32, torch.float64]:
    m = m.to(dt); D = DiamondANI(m, 0.5).to(dt)
    for si in [0.5, 1.0]:
        with torch.no_grad(): e = float(D(torch.tensor([[si]], dtype=dt)))
        out[(dt, si)] = (e, ref(m, si, dt))
for k, (e, r) in out.items(): print(k, f"module {e:.5f}  torchani {r:.5f}  diff {e-r:.5f}")
