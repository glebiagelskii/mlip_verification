"""Teacher MD of liquid water with ANI-2x, collecting every atom's AEV.

64 H2O in a periodic cube at 0.997 g/cm3 (L = 12.43 A > 2 x 5.1 A cutoff), random
orientations on a grid, brief relaxation, then Langevin MD at 300 K (dt 0.5 fs).
AEVs of all atoms are saved every 10 steps after equilibration -> water_aevs.npz.
"""
import os, time, warnings, numpy as np, torch
os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1"); warnings.filterwarnings("ignore")
import torchani
from ase import Atoms, units
from ase.md.langevin import Langevin
from ase.optimize import FIRE
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

rng = np.random.default_rng(0)
n_side, L = 4, (64 * 18.015 / (0.997 * 0.60221)) ** (1 / 3)
mol = np.array([[0, 0, 0], [0.9572, 0, 0], [0.9572 * np.cos(np.radians(104.52)), 0.9572 * np.sin(np.radians(104.52)), 0]])
pos, sym = [], []
for i in range(n_side):
    for j in range(n_side):
        for k in range(n_side):
            q = rng.normal(size=4); q /= np.linalg.norm(q); a, b, c, d = q
            R = np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                          [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])
            pos += list((mol - mol.mean(0)) @ R.T + (np.array([i, j, k]) + 0.5) * L / n_side); sym += ["O", "H", "H"]
atoms = Atoms(sym, positions=pos, cell=[L] * 3, pbc=True)
model = torchani.models.ANI2x(periodic_table_index=True)
atoms.calc = model.ase()
FIRE(atoms, logfile=None).run(fmax=0.1, steps=200)
MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=rng)
dyn = Langevin(atoms, 0.5 * units.fs, temperature_K=300, friction=0.02, rng=rng)

aevc = model.potentials.nnp.aev_computer
syms = list(model.symbols); idx = torch.tensor([[syms.index(s) for s in sym]])
cell = torch.tensor(atoms.cell.array, dtype=torch.float32); pbc = torch.tensor([True] * 3)
store = {"H": [], "O": []}; t0 = time.time()
def grab():
    c = torch.tensor(atoms.get_positions(), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        a = aevc(idx, c, cell, pbc)[0].numpy()
    for e in ("H", "O"):
        store[e].append(a[[s == e for s in sym]])
for step in range(3000):
    dyn.run(1)
    if step >= 600 and step % 10 == 0: grab()
    if step % 500 == 0: print(f"step {step}  T={atoms.get_temperature():.0f} K  {time.time()-t0:.0f}s", flush=True)
np.savez_compressed("water_aevs.npz", H=np.concatenate(store["H"]), O=np.concatenate(store["O"]))
print({e: np.concatenate(v).shape for e, v in store.items()}, f"{time.time()-t0:.0f}s")
