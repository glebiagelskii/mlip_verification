import numpy as np, torch, traceback, warnings; warnings.filterwarnings("ignore")
from aev_space import PairDiff, certify_boxes
from ani_dimer import ani2x
X = np.load("water_aevs.npz")["O"].astype(np.float32)[:2000]
active = np.where(np.abs(X).max(0) > 0)[0]; d = len(active)
mem = ani2x().potentials.nnp.neural_networks.members
P = np.zeros((d, 1008), np.float32); P[np.arange(d), active] = 1
model = PairDiff(mem[0].atomics["O"], mem[1].atomics["O"], torch.tensor(P), torch.zeros(1008))
lo = torch.tensor(X[:, active].min(0, keepdims=True)); hi = torch.tensor(X[:, active].max(0, keepdims=True))
try: print(certify_boxes(model, lo, hi, "CROWN"), certify_boxes(model, torch.cat([lo,lo]), torch.cat([hi,hi]), "CROWN-IBP"))
except Exception: traceback.print_exc()
