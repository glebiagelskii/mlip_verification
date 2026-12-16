"""Certified repulsion radius: smallest r* such that dE/dr <= 0 is PROVEN on [r*, 1.9] A."""
import json, torch, warnings; warnings.filterwarnings("ignore")
from bp_model import BP, DimerDeriv
from certify import Certifier
out = {}
for tag in ["A", "B"]:
    bp = BP(); bp.load_state_dict(torch.load(f"bp_{tag}.pt")); bp.eval()
    [p.requires_grad_(False) for p in bp.parameters()]
    c = Certifier(DimerDeriv(bp), 1, "CROWN")
    lo, hi = 0.3, 1.0           # certified at hi, fails at lo
    while hi - lo > 1e-3:
        m = (lo + hi) / 2
        if c.run([m], [1.9], 0.0, kind="upper", min_width=1e-6)["status"] == "CERTIFIED": hi = m
        else: lo = m
    # true turnover point from a very dense evaluation (for comparison only)
    r = torch.linspace(0.3, 1.9, 160001).unsqueeze(1)
    with torch.no_grad(): d = DimerDeriv(bp)(r).squeeze(1)
    true_r = float(r[(d > 0)].max()) if (d > 0).any() else None
    out[tag] = {"certified_radius_A": round(hi, 4), "dense_eval_last_positive_slope_A": true_r}
    print(tag, out[tag])
json.dump(out, open("radius.json", "w"), indent=1)
