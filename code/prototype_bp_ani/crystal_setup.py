"""Session setup for the crystal toy: paths and the model loader (import * from here after a kernel restart)."""
import sys
for p in ["/home/claude/ext/auto_LiRPA", "/home/claude/crown_mlip"]:
    if p not in sys.path: sys.path.insert(0, p)
import warnings; warnings.filterwarnings("ignore")
import torch
from crystal import SW, BPAtom, R0, NNB, Delta

CK = torch.load("/home/claude/crown_mlip/crystal_models.pt")


def view(m, nd):
    """Same weights on a domain where the first nd neighbours move."""
    if isinstance(m, SW): return SW(nd)
    v = BPAtom(nd, m.net[0].out_features, m.fmu, m.fsd); v.load_state_dict(m.state_dict())
    for p in v.parameters(): p.requires_grad_(False)
    return v.eval()


def mk(kind, nd):
    if kind == "ref": return SW(nd)
    m = BPAtom(nd, 64 if kind == "teacher" else 16, CK["fmu"], CK["fsd"]); m.load_state_dict(CK[kind])
    for p in m.parameters(): p.requires_grad_(False)
    return m.eval()
