# Patch and certify on a production MLIP: ANI-2x water in 3-D

**In short.** Fine-tuning one ANI-2x network (0.27% or 0.58% weight change) moves its certified O–H repulsion radius from 0.529 Å to 0.441 or 0.421 Å along the bond, and from 0.589 to 0.487 or 0.464 Å over H–O–H angles of 90–120°. The change elsewhere is certified to within 1.8–3.7× of the true maximum on a ±0.01 Å / ±1° box around equilibrium, but the certificate degrades quickly with box size (4–9× at ±0.02 Å / ±2°, 50–80× at ±0.05 Å / ±5°) and could not be made useful on the full vibrational box within budget.

![Patch and certify on ANI-2x water](ani_patch_certificates.png)

**Figure.** (a) Energy along one O–H bond (other bond 0.9572 Å, angle 104.52°) for ANI-2x member 0 and its two patches; dots mark the certified repulsion radius r* (∂E/∂r₁ ≤ 0 proven from r* to 0.863 Å, with a concrete violation within 10⁻³ Å below). (b) Certified bound on the patch-induced change of relative energies divided by the largest change found by a 21³ grid plus gradient ascent, over boxes around equilibrium. Solid: difference graph; dashed: the two networks bounded separately on the same 204 final boxes. Ratios use a lower bound on the true maximum, so true ratios are at most these.

## Setup
- **Model:** ANI-2x ensemble member 0 (TorchANI 2.16), written as an explicit auto_LiRPA graph over (r₁, r₂, cos θ). ANI is exactly invariant, so these three coordinates cover every configuration of the monomer. Agrees with TorchANI to 5×10⁻¹³ eV on 1,000 random geometries, and dE/dr₁ with autograd to 4×10⁻¹⁴ eV/Å. All certificates in float64.
- **Regression:** the module's 8-member ensemble reproduces the paper's 1-D water function to 6×10⁻¹⁴ eV/Å, so the paper's 0.5052 Å certificate carries over.
- **Patch targets:** ANI-2xr's weights could not be downloaded here (TorchANI's link returns 404; Hugging Face is blocked from this machine). Below 0.80 Å, targets are ANI-2x plus ANI-2xr's own xTB O–H repulsion term, offset to be continuous at 0.80 Å (up to +52 eV). Elsewhere, self-distillation replay labelled by the original member: r from 0.80 to 1.20 Å with θ 85–125°, and a wider set to 1.60 Å with θ 70–150°. L2 anchor μ‖θ−θ₀‖² (normalised), Adam, 3,000 steps, about 3.5 min each.
- **Patches:** light μ = 1 (0.27% relative weight change), main μ = 0.1 (0.58%). Change over the vibrational box (20,000 samples, r 0.85–1.10 Å, θ 90–120°): light 4.1 meV rms, 11.2 meV max; main 1.9 meV rms, 5.3 meV max. The stronger edit was also the more local one here, probably because the light patch had not converged.

## Certificate 1: certified repulsion radius r* (∂E/∂r₁ ≤ 0 proven on [r*, 0.863 Å], r₂ = 0.9572 Å)
| model | 1-D, θ = 104.52° | 2-D, θ = 90–120° |
|---|---|---|
| member 0 (original) | 0.529 Å (36 boxes, 38 s) | 0.589 Å (427 boxes, 241 s) |
| light patch (0.27%) | 0.441 Å (34 boxes, 33 s) | 0.487 Å (428 boxes, 239 s) |
| main patch (0.58%) | 0.421 Å (36 boxes, 41 s) | 0.464 Å (400 boxes, 242 s) |

Every certified radius has a concrete violation just below it (within 10⁻³ Å in r₁; the 2-D search resolves θ to 0.02 in cos θ), so the radii are sharp. The hole is worst at θ = 90°: the 2-D radius is 0.04–0.06 Å above the 1-D one, which a single 1-D scan misses. **The patches move the hole; they do not remove it.** As the paper argues, ANI's radial descriptors vanish at short range, so a fine-tune can only push the turnover down to about 0.42 Å, whereas ANI-2xr's explicit repulsion term removes it to 0.05 Å.

## Certificate 2: the patch's change to relative energies, |Δ| ≤ ε
Boxes r₁, r₂ ∈ 0.96 ± δr Å and θ ∈ 104.52 ± δθ°; best-first branch and bound with a 400-box budget (about 3 min per box size).

| patch | box | sampled max ≥ | ε, difference graph | ratio | ε, networks separately (same boxes) | ratio |
|---|---|---|---|---|---|---|
| light patch (mu=1) | ±0.01 Å, ±1° | 0.98 meV | 1.81 meV | 1.8× | 3.27 meV | 3.3× |
| light patch (mu=1) | ±0.02 Å, ±2° | 1.80 meV | 7.96 meV | 4.4× | 11.97 meV | 6.7× |
| light patch (mu=1) | ±0.05 Å, ±5° | 3.20 meV | 158.92 meV | 49.7× | 181.36 meV | 56.7× |
| main patch (mu=0.1) | ±0.01 Å, ±1° | 0.50 meV | 1.81 meV | 3.7× | 3.10 meV | 6.2× |
| main patch (mu=0.1) | ±0.02 Å, ±2° | 0.98 meV | 8.55 meV | 8.7× | 12.43 meV | 12.7× |
| main patch (mu=0.1) | ±0.05 Å, ±5° | 1.98 meV | 157.93 meV | 79.9× | 179.79 meV | 91.0× |

**Full vibrational box** (r 0.85–1.10 Å, θ 90–120°): stopped after 504 boxes (230 s) with ε = 23.6 eV against a sampled maximum of 12.0 meV. Not certified at useful tightness within budget.

## What this shows, and what it doesn't
- **Shown on a production model:** a fine-tune moves an O–H hole; the certified repulsion radius before and after is sharp (within 10⁻³ Å of a concrete counterexample); and the patch's change near equilibrium is certified within 2–4× of the true maximum in three dimensions, in float64.
- **Not shown:** that the certificate scales to the vibrational box. On silicon, difference propagation was 1.2–3× tight on thermal boxes. Here it gains only 1.1–1.8× over bounding the two networks separately, and **its ε barely depends on the edit size** (1.81 meV for both patches at ±0.01 Å). So the bound is dominated by relaxation slack that does not shrink with the edit, not by the edit itself.
- **Why, as far as I can tell:** the Lemma-1 operator (custom CELU-difference op), whose slack scales with the edit, gave loose bounds in auto_LiRPA 0.8. Inside the full graph, the bounds auto_LiRPA computes for its inputs come out far looser than the same quantities bounded alone: about 80× at the third layer. So I used the explicit form celu(z+δz) − celu(z), still propagating δz layer by layer. That form is sound and tight on small boxes, but its slack scales with the width of z, not with δz. Fixing the operator's integration (for example, by supplying its inputs' bounds from separate CROWN passes) is the most likely route to silicon-like tightness, and to the full vibrational box.
- **float32 against float64:** on the ±0.05 Å / ±5° box, Δ computed in float32 differs from float64 by at most 0.001 meV, far below every ε here.

## Files
`ani_patch_certificates.csv` (every certificate row), `ani_patch_certificates.png`, `ani_patch_code_and_weights.zip` (`water3d.py`, `cert3d.py`, both patches' weights, the fine-tuning data). The code also needs the paper's prototype (`ani_water_generic.py`, `ani_water.py`, `ani_dimer.py`) and auto_LiRPA 0.8 from GitHub.
