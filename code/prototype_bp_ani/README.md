# Certified hole checks for ML interatomic potentials — day-1 prototype

**Question.** Can off-the-shelf neural-network verification (auto_LiRPA: IBP / CROWN bound propagation + branch-and-bound) *prove* that an ML interatomic potential has no short-range hole, instead of checking a finite scan?

**Answer on a toy Behler–Parrinello (BP) model: yes, cheaply and tightly.** Everything below ran on 2 CPU cores in under a minute (plus about 1 min of training).

## Setup
- **Reference:** pairwise Morse (D = 2 eV, a = 1.5 Å⁻¹, rₑ = 2 Å).
- **Model:** radial BP. 10 Gaussian G2 functions with a cosine cutoff (r_c = 5 Å), a 10→24→24→1 tanh atomic net, energy = sum of atomic energies. Trained on dimers and trimers (`train.py`).
  - **Model A:** training distances ≥ 1.0 Å (repulsive wall sampled).
  - **Model B:** training distances ≥ 1.5 Å (wall unsampled, like near-equilibrium datasets).
  - **A + planted fault:** model A plus a narrow (w = 0.006 Å) negative radial channel at 1.2268 Å. This is an injected fault with known ground truth.
- **Certifier:** `certify.py`. Branch-and-bound over input boxes. Each box ends CERTIFIED (sound bound), FALSIFIED (concrete violating point) or UNDECIDED.
- **The derivative is certified too.** dE/dr is written out by the explicit chain rule (`DimerDeriv`), so monotone repulsion is bounded directly.
- **Trimers are certified over a box in distance space** (r12, r13, r23). A radial-only model depends on distances only, so this box contains every physical triangle in it (a superset, so the claim is stronger).

## Results

**P1, energy floor E_dimer(r) ≥ 0 eV on [0.6, 1.4] Å**

| Model | Dense scan 0.05 Å | 0.02 Å | 0.01 Å | Certifier (CROWN) |
|---|---|---|---|---|
| A | no violation | no violation | no violation | **CERTIFIED**, 5 boxes, 0.3 s |
| B | no violation | no violation | no violation | **CERTIFIED**, 3 boxes, 0.2 s |
| A + fault | **misses hole** | **misses hole** | finds it | **FALSIFIED** at r = 1.225 Å (E = −1.76 eV), 9 boxes |

**P2, monotone repulsion dE/dr ≤ 0** on [0.6, 1.9] Å: CERTIFIED for A and B, FALSIFIED for A + fault.
Extending the interval downwards exposes **natural extrapolation holes** (nothing planted): the walls of both models turn over at short range.

| Model | Certified repulsion radius r* (dE/dr ≤ 0 proven on [r*, 1.9] Å) | True turnover (dense eval) |
|---|---|---|
| A (wall sampled ≥ 1.0 Å) | **0.4586 Å** | 0.4585 Å |
| B (wall unsampled ≥ 1.5 Å) | **0.5516 Å** | 0.5514 Å |

The bound is essentially tight (within 2×10⁻⁴ Å). Model B's wall is also badly *soft*: it plateaus at about 7 eV where the reference exceeds 25 eV. That is exactly the softening-then-hole pattern seen in foundation MLIPs.

**P3, trimer energy floor E ≥ min(reference) − 1 eV on r12 ∈ [0.6, 1.4], r13, r23 ∈ [1.2, 4.0] Å (3-D)**

| Model | Certifier | Grid 11³ / 21³ / 41³ | Grid 81³ (531k evals) | Random, 3,273 pts |
|---|---|---|---|---|
| A | **CERTIFIED**, 433 boxes, 2.5 s | — | — | — |
| B | **CERTIFIED**, 207 boxes, 2.0 s | — | — | — |
| A + fault | **FALSIFIED**, 3,273 boxes, 5.3 s | all miss | finds it | finds it |

## Honest reading
- **The certificate's real value is on the clean models.** A scan can only say "no violation found". The certificate says "no violation exists" over a continuum. On the faulty model, random sampling found this particular (not very narrow) 3-D fault with the same budget. Grids up to 41³ missed it.
- **The "certified repulsion radius" is a new, model-intrinsic, provable number.** It is a sharper replacement for eyeballing dimer curves, and it is the natural headline quantity.
- **Not yet shown:** scaling to message-passing models (MACE: spherical harmonics, tensor products), to higher-dimensional environment boxes, and to many elements. Soundness relies on auto_LiRPA's float32 bounds, so a final claim should add a small margin or use float64.

## Next steps (for the week)
1. **ANI-2x via TorchANI** (a real BP-style potential): certified repulsion radius for every element pair.
2. **Scaling plot:** boxes and time against input dimension (dimer → trimer → 4–6 atom clusters).
3. **Compare IBP, CROWN and α-CROWN,** with tighter relaxations where branch-and-bound blows up.
4. **The bridge to sampling guarantees** (Ananth & Yue 2610.15078): one-sided bounds plus a certified tail.

## Reproduce
```
pip install torch matplotlib graphviz onnx onnxruntime
git clone https://github.com/Verified-Intelligence/auto_LiRPA   # v0.8.0; PyPI version is outdated
export PYTHONPATH=$PWD/auto_LiRPA
python train.py && python experiments.py && python radius.py
```
(auto_LiRPA pins Python 3.11; on newer Python, using it from source via PYTHONPATH worked here.)

---

# Day 1b: ANI-2x (a real, published potential)

**Pipeline.** `ani_dimer.py` re-implements the ANI-2x dimer energy and dE/dr explicitly from TorchANI 2.15's weights, in a form auto_LiRPA can bound:
- 8-member ensemble, 7 elements, CELU(α = 0.1) written exactly as relu(x) + α(e^{−relu(−x)/α} − 1);
- for a dimer only the radial AEV block of the partner element is non-zero, so the first layer reduces to a 192×16 slice.

**Validation against raw TorchANI:** energies agree to ~1e-6 eV for r < 5.1 Å (the AEV cutoff), and dE/dr matches autograd to ~1e-5 eV/Å.

**Certifier.** Full CROWN through 16 networks is tight but slow (~0.8 s per box, OOM in batches). CROWN-IBP on narrow boxes is the sweet spot: ~0.15 eV/Å slack at 1e-4 Å width, 30 ms per box. `certify.certified_lower_end` runs one pruned branch-and-bound pass per pair. All 28 pairs took about 7 minutes on 2 CPU cores.

**Certified repulsion radius r\*** (dE/dr ≤ 0 proven on [r\*, r_eq − 0.1 Å]); "wall max" = highest energy on the wall relative to separated atoms:

| pair | r_eq (Å) | **r\* certified** | turnover (dense) | wall max (eV) | boxes | time (s) |
|---|---|---|---|---|---|---|
| H–H | 0.80 | **0.4075** | 0.4063 | **0.21** | 1034 | 16 |
| H–C | 1.43 | **0.7912** | 0.7907 | 9.62 | 1757 | 23 |
| H–N | 1.59 | **0.7248** | 0.7235 | 4.36 | 4675 | 40 |
| H–O | 1.11 | **0.6564** | 0.6555 | 2.80 | 1039 | 15 |
| H–S | 1.38 | **0.8651** | 0.8644 | 4.20 | 1237 | 16 |
| H–F | 0.93 | **0.5405** | 0.5403 | 2.49 | 273 | 10 |
| H–Cl | 1.28 | **0.7649** | 0.7647 | 6.82 | 281 | 11 |
| C–O | 1.14 | **0.7937** | 0.7933 | 6.01 | 582 | 11 |
| N–N | 1.10 | **0.7669** | 0.7666 | 7.46 | 434 | 10 |
| N–O | 1.12 | **0.7816** | 0.7813 | 8.45 | 556 | 11 |

The certified radius always sits just above the true turnover point (by ≤ 1.3e-3 Å), as a sound bound should.

**Findings (all checked against raw TorchANI):**
1. **Every ANI-2x pair has a short-range hole.** Energies return to ≈ 0 eV (separated-atom level) below ~0.4 Å.
   - **The cause is architectural:** the radial AEV shifts start at 0.8 Å with η = 19.7 Å⁻², so the radial features vanish as r → 0 and the two atoms stop "seeing" each other.
   - This is the *prior* explanation for holes from our earlier discussion, made concrete.
2. **The walls are low.** H–H peaks only 0.21 eV above separated atoms at 0.41 Å; raw TorchANI gives +0.21 eV at 0.4 Å vs −2.7 eV at 0.74 Å. The physical H₂ wall at 0.4 Å is several eV higher.
3. **Isolated heavy-element dimers are far off-distribution for ANI-2x** (it was trained on near-equilibrium organic molecules). Their curves are positive and non-monotone; C–C sits at +11.5 eV at 0.8 Å and −0.2 eV at 0.4 Å. Their "r_eq" values in `ani_radius.json` are therefore not meaningful, and they are left out of the table.

**Caveat on interpretation.** Diatomics are an extreme off-distribution probe for ANI. Finding 1 nonetheless carries over to molecules: a squeezed pair loses its mutual radial interaction whatever else is around. Next step: certify in molecular context, e.g. an H atom pushed into CH₄ or H₂O (3–6 dimensional boxes), which is the fair test.

Figure: `ani2x_dimers.png`.

---

# Day 1c: ANI-2x water, compressing one O–H bond (molecular context)

**Setup.** O at the origin, H2 fixed (0.9572 Å, H–O–H angle 104.52°), H1 moved along its O–H bond: r ∈ [0.05, r_eq − 0.1]. `ani_water.py` writes *all* of ANI-2x's AEV terms explicitly:
- radial terms;
- angular terms 2((1 + cos(acos(0.95 cos θ) − θₛ))/2)^ζ with ζ = 14.1, rewritten as 0.95c cos θₛ + √(1 − 0.9025c²) sin θₛ and exp(ζ log(·)).

dE/dr is carried alongside the value with forward-mode dual numbers, so the derivative is a plain boundable graph. Guards of the form relu(x − c) + c are exact identities on the certified range; they only stop loose intermediate bounds leaving the domain of log and √.

**Validation:** energy matches raw TorchANI to 2.4e-4 eV after a constant self-energy offset (float32 rounding at ~2,000 eV magnitude); dE/dr matches autograd to 2e-5 eV/Å.

**Result:**

| quantity | value |
|---|---|
| r_eq (1-D scan) | 0.9635 Å |
| **certified repulsion radius r\*** (dE/dr ≤ 0 proven on [r\*, 0.863]) | **0.5052 Å** |
| true turnover (dense evaluation) | 0.5046 Å |
| wall height at turnover | 8.5 eV above minimum |
| energy at 0.3 / 0.2 Å | 5.8 / 4.3 eV above minimum (falling: a hole) |
| cost | 6,010 boxes, 99 s, 2 CPU cores (CROWN-IBP, tolerance 2e-5 Å) |

**What the bound method had to get right:**
- Plain IBP certified nothing.
- CROWN-IBP at 2e-4 Å tolerance stopped at 0.603 Å, conservative by 0.1 Å.
- Measured slack at r = 0.58 Å: CROWN-IBP gives ub = +12.3 eV/Å at 2e-4 Å width but −21.6 at 5e-5 Å (true −24.2); full CROWN is near-exact (−24.19) but costs ~12 s per box.
- So a finer tolerance with CROWN-IBP is the practical recipe, with full CROWN for the last few boundary boxes as an option.

**Interpretation.**
- In molecular context ANI-2x *does* build a real wall: 8.5 eV, against about 0.2 eV for the isolated H–H dimer.
- But it still turns over at 0.505 Å. The true PES must rise without limit as r → 0 (nuclear repulsion ~ Z_O Z_H / r), so everything inside r\* is provably unphysical model behaviour.
- The barrier is far above thermal energies, so this is irrelevant for ordinary MD. It matters for high-energy collisions, shocks, radiation damage, and any sampler that drives atoms together.

Figure: `ani2x_water_OH.png`.

---

# Day 1d: does TorchANI's shipped fix (ANI-2xr) remove the hole? Yes, on this test.

**ANI-2xr** is TorchANI's "ANI-2x with an added repulsion potential and smoother PES". It differs from ANI-2x in:
- a smooth exponential cutoff exp(1 − 1/(1 − (r/r_c)²)) instead of cosine;
- GELU activations and bias-free layers;
- a different element order;
- Grimme's xTB repulsion E = y_ab/r · exp(−√α_ab · r^k) (r in Bohr, k = 1.5, or 1 for H–H).

**New engineering:**
- **erf bound (`erf_bound.py`).** auto_LiRPA has no rule for erf, which GELU's derivative needs. erf is odd and S-shaped with its inflection at 0, so it is registered for `onnx::Erf` as a subclass of auto_LiRPA's generic S-shaped bound, in the same way auto_LiRPA itself implements arctan. Fuzz test: 1,800 random boxes (erf, GELU, GELU′), 0 violations.
- **Generic water module (`ani_water_generic.py`)** for both models. Validated against TorchANI on the real ANI-2x weights, on ANI-2xr's architecture with random weights (repulsion included) and on the real ANI-2xr weights: max deviation 2.4e-4 eV; dE/dr matches autograd.
- **Exact guards against overflow** on wide boxes:
  - relu on squares inside exp(−η x²) (squares are ≥ 0);
  - a floor on the cutoff denominator (true value ≥ 0.83 on every certified geometry).
- **Branch-and-bound** starts from 5 mÅ boxes and treats any non-finite bound as "split, never certify".

**Result (same O–H compression test as Day 1c):**

| | ANI-2x | **ANI-2xr** |
|---|---|---|
| r_eq | 0.9635 Å | 0.9634 Å |
| dE/dr ≤ 0 certified on | [0.5052, 0.863] Å | **[0.05, 0.863] Å, the whole interval** |
| true turnover (dense) | 0.5046 Å | none |
| E − E_min at 0.5 / 0.3 / 0.1 Å | 8.5 / 5.8 / — eV (falling) | 23.8 / 120.5 / 770.7 eV (rising) |
| cost | 6,010 boxes, 99 s | 4,209 boxes, 142 s |

**Reading.** The shipped fix provably removes the O–H compression hole on this slice, down to 0.05 Å, where the energy is 1,730 eV above the minimum. Near equilibrium the two models are almost identical (see figure), so the repulsion term changes only the short-range region.

**Scope.**
- This is one 1-D slice (one O–H compressed, rest of H₂O frozen).
- It does not certify ANI-2xr everywhere: other pairs, angles, and multi-atom compressions are the next tests, and the trimer/angle boxes give the cost-vs-dimension plot.
- Below 0.05 Å was not tested; the xTB term grows like 1/r there.

Figure: `ani2x_vs_ani2xr_water.png`. ANI-2xr weights are from Hugging Face `roitberg-group/ani2xr` (`ani2xr.pt`), not redistributed here.

---

# Day 2: certified equivalence. The fix provably changed nothing near equilibrium.

**Question.** ANI-2xr removes the short-range hole (Day 1d). Did it also change the model where it was already fine? Sampling can only say "no difference seen". Here we **prove** an upper bound.

**What is certified.** The relative-energy difference between the two models on the same H₂O slice (one O–H length r, rest fixed):

  Δ(r) = [E₂ₓ(r) − E₂ₓ(r₀)] − [E₂ₓᵣ(r) − E₂ₓᵣ(r₀)],  r₀ = 0.9634 Å (equilibrium).

Relative energies are what MD, vibrations and thermodynamics use. The absolute energy zeros of the two models differ, so comparing them would be meaningless.

**How (`equivalence.py`).**
- Both boundable models go into **one graph**, `E₂ₓ − E₂ₓᵣ − c`, and auto_LiRPA (CROWN-IBP) bounds the difference directly.
- Branch-and-bound over r: every box carries a sound bound on |Δ|. The certified ε is the largest box bound over a partition of the interval, so it is valid at every stage.
- Boxes are split, largest bound first, until they are within 5% (or 1 meV) of the largest |Δ| seen at a concrete point, or reach the minimum width (2e-5 Å).

**Result:**

| interval (Å) | **certified ε = proven max \|Δ\|** | true max \|Δ\| (dense, 4,001 pts) | boxes | time |
|---|---|---|---|---|
| near equilibrium [0.90, 1.03] | **7.5 meV** | 0.6 meV | 13,286 | 6.5 min |
| vibrational [0.85, 1.10] | **8.7 meV** | 2.0 meV | 26,061 | 12.3 min |
| wide [0.80, 1.20] | **14.9 meV** | 7.1 meV | 40,880 | 19.9 min |
| short range [0.50, 0.80] | 16.0 eV (upper bound) | 15.3 eV | 1,541 | 0.8 min |

**Reading.**
- Over the vibrationally relevant range the two models are **proven** to agree within 8.7 meV, about 0.2 kcal/mol, five times tighter than chemical accuracy (≈ 43 meV).
- At short range they differ by up to ~15 eV, exactly where the fix acts.
- So this is a certified "fixed X, changed nothing elsewhere by more than ε" statement: the collateral-damage check that any model edit (fine-tune, LoRA, LLM weight edit, distillation, quantisation) needs, and that sampling cannot give.

**Tightness.**
- The certified ε is 2–12× the true maximum. That is still small in absolute terms.
- In every interval the loosest box sits at the lower edge (0.80, 0.85, 0.90 Å), where both energies change fastest, and it is already at the minimum box width.
- So the bound would tighten with a smaller minimum width or full CROWN on those few boundary boxes (as found on Day 1c), at more cost.

**Scope.** One 1-D slice of one molecule, float32. Extending equivalence certificates to higher-dimensional regions and to message-passing models is the open part.

Figure: `equivalence_water.png`.

---

# Day 2b: certification in AEV (descriptor) space. A clear negative result.

**Idea.** For descriptor models (Behler–Parrinello, ANI, ACE), E = Σᵢ NN(AEVᵢ). Certify the per-atom networks directly over a region of descriptor space covering every environment of a target system. Then any configuration whose environments lie in that region has |E_s − E_t| ≤ N·ε, and the free energy per atom differs by ≤ ε.

**Setup.**
- **Teacher data:** ANI-2x MD of 64 H₂O, periodic, 0.997 g/cm³, Langevin at 300 K, 1.2 ps sampled every 5 fs (`water_md_aevs.py`). That gives 15,360 O and 30,720 H AEVs; 128 of the 1,008 AEV components are active for water.
- **Teacher/student stand-in:** two members of the ANI-2x ensemble. They share the AEV exactly and are genuinely different networks.
- **What is certified:** |NN₀ − NN₁ − c|, where c is the mean per-atom offset (a constant per element, physically irrelevant at fixed composition). The true maximum on the data is 0.13 eV for O and 0.08 eV for H.

**Result 1: regions that cover the data (`aev_space.py`).** Certified ε in eV per atom; true maximum ~0.1 eV.

| region | boxes | O: certified ε | H: certified ε | time |
|---|---|---|---|---|
| one axis-aligned box | 1 | 5,040 | 11,566 | 0.2 s |
| one principal-component box | 1 | 4,464 | 15,721 | 0.1 s |
| 16 clustered PC boxes | 16 | 2,975 | 9,899 | 0.4 s |
| 128 clustered PC boxes | 128 | 1,631 | 6,208 | 2–3 s |
| 1,024 clustered PC boxes | 1,024 | 884 | 2,898 | 13–18 s |

Speed is not the problem (~10 ms per box). **Tightness is:** even with 1,024 data-aligned boxes the bound is about 10⁴ times the true difference, and it improves only ~2× per 8× more boxes.

**Result 2: local boxes around recorded AEVs (`aev_local.py`, O).** Half-width f × (std of each principal component); 512 boxes. Coverage = the fraction of AEVs from the *other half* of the trajectory (in time) that fall inside some box.

| f | median bound (eV) | max bound (eV) | held-out coverage |
|---|---|---|---|
| 0.01 | 0.16 | 0.82 | 0% |
| 0.03 | 0.21 | 1.2 | 0% |
| 0.1 | 0.56 | 10.7 | 0% |
| 0.3 | 17 | 84 | 0% |
| 1.0 | 436 | 918 | 0.05% |

Local boxes certify tightly (0.16 eV against a true 0.13 eV), but **no new environment from the same simulation falls inside them**. In 128 dimensions a new environment almost always leaves every recorded box in at least one component, and a box must cover all components at once.

**Conclusion.** Worst-case certification over "all thermal environments of liquid water" in descriptor space is out of reach for box-based bound propagation. This is the usual dimensional barrier of neural-network verification, here measured for an MLIP. It sets the scope of the method:
- **Certificates are strong on low-dimensional, physically chosen families of configurations:** pair and bond scans, angle bends, compression, reaction or NEB paths (1-D), rigid-body scans of two molecules (≤ 6-D), and equivalence of two models along any of these.
- **For whole thermal ensembles, guarantees must be statistical** (conformal or PAC-type bounds over the sampled distribution), not worst-case.

Files: `water_md_aevs.py`, `aev_space.py`, `aev_local.py`, results in `aev_space.json` and `aev_local.json` (the 23 MB AEV file is not included).

---

# Day 2c: a certified approximation chain, tight over a full configuration space

**Why.** ANI-2x's ensemble vs a single member over the 3-D water box was *not* tractable. Nine large networks, each outputting absolute atomic energies of ~2,000 eV, plus angular powers ζ = 14, leave CROWN-IBP slack of ±1,000 eV at 0.01 Å boxes. Full CROWN cut that to ~±3 eV, but at 16–34 s per box, levelling off around 1 eV against a true 3 meV (`monomer.py`, `certify_monomer.py`). So the "series of successive approximations" idea is demonstrated on a fully controlled chain instead (`toy_chain.py`):

  **reference** (closed-form flexible water: Morse O–H ×2, harmonic bend, stretch–stretch coupling) → **teacher** (BP-style network, 3,010 parameters, fitted to the reference) → **student** (370 parameters, distilled from the teacher).

**Certified over the molecule's whole internal configuration box:** r₁, r₂ ∈ [0.87, 1.07] Å and θ ∈ [94.5°, 114.5°], in 3-D, for relative energies Δ_AB(x) = [E_A(x) − E_A(x₀)] − [E_B(x) − E_B(x₀)].

| link | RMSE | **certified ε** | true max (61³ grid) | boxes | time | actual \|ΔF\| at 300 K |
|---|---|---|---|---|---|---|
| teacher vs reference | 17 meV | **57.4 meV** | 56.6 meV | 4,173 | 9.5 s | 4.8 meV ✓ |
| student vs teacher | 8 meV | **28.5 meV** | 26.9 meV | 9,601 | 23 s | 2.6 meV ✓ |
| student vs reference (direct) | — | **75.2 meV** | 73.7 meV | 1,881 | 5.6 s | 7.4 meV ✓ |
| chain bound ε_TR + ε_ST | | **85.9 meV** | | | | |

**Reading.**
- **Tight:** every certificate is within 1.5–6% of the true maximum, over the full 3-D space, in seconds.
- **The chain works:** certifying each link separately gives |student − reference| ≤ 85.9 meV, sound and only 14% above the direct certificate. That is the "trust once, certify every derived model" structure: in practice the first link (teacher vs DFT) is validated statistically and every later link is certified.
- **The free-energy theorem checks out numerically:** the actual configurational free-energy differences (300 K, quadrature with the internal-coordinate measure) are all ≤ ε, by about 10×, as expected since a worst-case energy bound is conservative for Boltzmann averages.
- **Worst case vs typical error:** maximum errors are 3–4× the RMSE. This is exactly the gap between testing-style metrics and a certificate.

**Contrast with ANI-2x.** The method is tight when the networks are of modest size and output small energy scales (or differences of them). Large production ensembles outputting absolute energies need tighter relaxations (full or α-CROWN), output scaling, or architectural choices that make certification cheap: a target for "certifiable-by-design" MLIPs.

Figure: `toy_chain.png`; results: `toy_chain.json`; trained models: `toy_chain_models.pt`.

# Day 2d: silicon crystal. Why teacher-vs-student bounds were loose (diagnosis)

**System.** One Si atom in diamond silicon with its 28 neighbours within 5 Å (`crystal.py`). Reference: Stillinger–Weber (−4.3366 eV/atom on the lattice, matching the literature). Teacher: Behler–Parrinello-style net, 8 radial + 6 angular descriptors, two tanh layers of width 64, trained on all neighbours displaced by up to ±0.25 Å per component (test RMSE 6.8 meV). Student: width 16, distilled from the teacher. Domain: the first *n* neighbours displaced by ±δ per component (dimension 3*n*), every point a real geometry.

**What went wrong** (12-D, δ = 0.02 Å, student vs teacher, true maximum ≥ 1.3 meV):

| Attempt | Certified bound |
|---|---|
| CROWN on the energy difference, one box | 284 meV |
| α-CROWN, one box | 287 meV (no gain) |
| CROWN + 20,000 boxes | 62 meV |
| Force-path bound (bound ∇Δ on nested boxes, integrate from the lattice; `crystal_grad.py`) | 51 meV |
| Same, geometry and descriptors shared between the two networks | 37 meV |

**Diagnosis.**
- **Not dimension, not descriptors:** descriptor bounds are within 10–20% of their true ranges, and each model's force bound alone is only 1.1× (SW), 3.4× (teacher) and 2.5× (student) too wide.
- **Not network conditioning:** a path-norm penalty cut the absolute path norm by up to 100× (`crystal_lam.py`, `crystal_lam.json`) but barely moved the bound (46 → 40 meV), and only tightened it at the cost of 3× worse accuracy.
- **The cause is the subtraction:** each model's force varies by ~3 eV/Å across the box, while their difference varies by ~0.17 eV/Å. A bound on A − B needs an upper relaxation for one network and a lower one for the other, so their slacks add. Each network must be bounded to ~ε over its own range (~5% here). Two independently trained networks share no hidden structure for the bound to cancel.

Consequence: **certify relationships between a network and a modification of it** (fine-tuned, pruned, quantised), where the difference can be propagated directly.

# Day 2e: patch a hole by fine-tuning, then certify (1) the hole is gone and (2) nothing else broke

**Setup** (`crystal_patch.py`, `crystal_patch_cert.py`, `diffverify.py`, `crystal_patch_sweep.py`).
- **The hole:** push one first-shell neighbour in along its bond. Training only reached 1.92 Å; below that the teacher softens (at 1.5 Å it is 3.3 eV below SW) and below ~1.27 Å it turns attractive.
- **The patch:** fine-tune on SW energies of compressed-bond configurations (r = 1.15–1.95 Å, others jiggled ±0.05 Å), with self-distillation replay (the old data and ±0.1 Å thermal samples, labelled by the *original teacher*), gradient clipping and an L2 anchor μ‖θ − θ₀‖² (learning rate 1e-4, 4,000 steps, ~30 s). Plain fine-tuning on SW replay fixed the hole but raised thermal error 2.2 → 52–221 meV (catastrophic forgetting); self-distillation plus the anchor is what made the patch local.
  - **Light patch:** μ = 1, 0.6% weight change, thermal RMSE vs SW 5.5 meV.
  - **Main patch:** μ = 0.3, 1.6% weight change, thermal RMSE vs SW 8.2 meV.
- **Difference propagation** (`diffverify.py`): the graph carries the teacher's activations *a* and the differences *da* layer by layer. Linear steps are exact. For tanh, a custom auto_LiRPA op bounds tanh(z + d) − tanh(z) = d·tanh′(ξ) by chords in *d*, so its slack scales with |d|, not with the network's range (ReluDiff/NeuroDiff idea, Paulsen et al. 2020, adapted to tanh). Soundness: every bound contained every sampled point.

**Certificate 1: repulsion along the compressed bond, dE/dr < 0 on 1.20–2.00 Å** (CROWN on the forward-mode gradient, 1-D branch and bound):

| Model | Result |
|---|---|
| Original teacher | **fails**: counterexample at r = 1.25 Å, dE/dr = +0.03 eV/Å |
| Light patch | certified (11 boxes, ~6 s) |
| Main patch | certified (7 boxes, ~3 s) |

**Certificate 2: |[P(u) − P(0)] − [T(u) − T(0)]| ≤ ε on the thermal box** (`crystal_patch_sweep.csv`). Ratios are certified ε divided by the largest change found by sampling (a lower bound on the true maximum, so the true ratio is at most this):

| Patch | Dims | δ (Å) | True max ≥ (meV) | Naive | Difference, 1 box | Difference + BaB (1.5k boxes, ~25 s) |
|---|---|---|---|---|---|---|
| light | 12 | 0.01 | 2.1 | 5.5× | 2.2× | **1.2×** (2.5 meV) |
| light | 12 | 0.02 | 5.3 | 12× | 3.2× | **1.4×** (7.7 meV) |
| light | 12 | 0.05 | 21 | 44× | 6.1× | **2.4×** (50 meV) |
| light | 12 | 0.10 | 70 | 58× | 5.4× | **3.0×** (208 meV) |
| light | 48 | 0.01 | 2.3 | 8.4× | 2.8× | **1.8×** (4.1 meV) |
| light | 48 | 0.02 | 5.5 | 20× | 4.4× | **2.4×** (13 meV) |
| light | 48 | 0.05 | 21 | 75× | 8.0× | **4.5×** (96 meV) |
| light | 48 | 0.10 | 69 | 66× | 6.2× | **4.4×** (305 meV) |
| main | 12 | 0.01 | 3.3 | 7.0× | 4.9× | **2.1×** (7.2 meV) |
| main | 12 | 0.02 | 9.5 | 11× | 6.8× | **2.8×** (26 meV) |
| main | 12 | 0.05 | 39 | 30× | 11× | **4.4×** (170 meV) |
| main | 12 | 0.10 | 108 | 41× | 10× | **6.0×** (644 meV) |
| main | 48 | 0.01 | 3.3 | 10× | 6.4× | **3.4×** (11 meV) |
| main | 48 | 0.02 | 8.9 | 19× | 9.6× | **4.9×** (43 meV) |
| main | 48 | 0.05 | 36 | 51× | 15× | **8.5×** (305 meV) |
| main | 48 | 0.10 | 103 | 48× | 12× | **8.8×** (905 meV) |

**Reading.**
- **The two-certificate story works end to end:** the patch provably removes the hole on 1.20–2.00 Å, and provably changes energies on the thermal domain by at most a few meV at δ ≤ 0.02 Å.
- **Difference propagation is what makes the second certificate usable:** 1.2–3× of the true maximum for the light patch at 12-D (vs 5.5–58× naive), 1.8–4.5× at 48-D.
- **Tightness tracks the size of the edit:** the 0.6% patch certifies about twice as tightly as the 1.6% patch. A smaller edit gives a tighter certificate, which matches the method's slack scaling with |d|.
- **Dimension costs a factor ~1.5–2,** not orders of magnitude, from 12-D to 48-D.
- **Caveats:**
  - Single-atom site energy, not a full periodic cell.
  - The patch is still soft compared with SW (repulsive, but about 2.7 eV too low at 1.5 Å for the main patch); certificate 1 is about the sign of the force, not its accuracy.
  - The true maximum is sampled, so ratios are upper estimates of the true slack.
  - Networks here are very sensitive to their weights (a 0.6% change moves energies by tens of meV at δ = 0.1 Å), traced to feature normalisation by very small spreads. Worth fixing in a cleaner toy.
  - Differential verification itself is known (compressed image classifiers); the new parts here are the MLIP setting, physical domains and the pairing with a hole certificate.

Figure: `crystal_patch_certificates.png`. Models: `crystal_patched.pt` (teacher, light and main patches, settings).
