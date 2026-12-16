# Patching and certifying a production silicon NEP

**Model.** The published GPUMD silicon potential `Si_2022_NEP4_3body.txt` (NEP4, 3-body, cutoff 5 Å, 55 descriptors, one tanh layer of 50 neurons, no ZBL). I re-implemented it in PyTorch. The re-implementation matches the official NEP_CPU evaluator, compiled from source here, to 2e-15 on descriptors and 5e-15 eV on per-atom energies. All three patched `nep.txt` files were re-read by NEP_CPU and agree with the PyTorch weights to ≤ 6.2e-15 eV.

**The hole.** Take an atom in the diamond lattice and move one of its first-shell neighbours along the bond. The site energy peaks at **2.83 eV at r = 1.353 Å** and then falls as the atoms are pushed closer together. Stillinger–Weber is about 9 eV at that distance. Between 1.6 and 2.0 Å, the NEP is already 0.56–0.76× as stiff as SW.

![Silicon NEP: patches and certificates](nep_si_certificates.png)

(a) Compression curves for the original NEP and three network-only fine-tunes, with SW for reference. Dots mark the certified repulsion radius r*: dE/dr ≤ 0 is proven from r* out to 2.25 Å, and a concrete violation lies within 1e-3 Å below r*. (b) Certified bound on the patch-induced change in relative site energy over 12-D thermal boxes, divided by the largest change found by sampling. Solid lines: difference graph with branch and bound. Dashed lines: the two networks bounded separately.

## Certificate 1: repulsion radius (sharp)

| model | nep.txt W0 change | r* 1-D | r* 2-D (with transverse displacement) |
|---|---|---|---|
| original | – | 1.3529 Å | 1.3542 Å |
| hole-moving light | 4.30 % | 1.3239 Å | 1.3252 Å |
| hole-moving main | 22.86 % | 1.2065 Å | 1.2065 Å |
| certifiability-aware | 0.09 % | 1.3529 Å (unchanged) | – |

Each certificate takes 26–31 boxes and about 4 s in 1-D, and 430–560 boxes and 30–40 s in 2-D. Every r* has a counterexample within 1e-3 Å, so the certificates are tight to that precision.

**The hole moves but is never removed.** Fine-tuning only the network cannot remove it. The largest energy that the output layer can add is bounded by Σ|w1| = 23.8 eV. Pushing the wall harder needs ever-larger first-layer edits, which in turn spoil thermal accuracy. The main patch moves the turnover to 1.21 Å with a 9.9 eV peak. That is near SW at the same distance, but the curve still turns over. A real fix would need the descriptor coefficients or a ZBL term, which NEP4 supports, to be part of the edit.

## Certificate 2: what else did the edit change?

The bound is on |ΔE_site| over 12-D boxes, where each coordinate of the first four neighbours moves within ±δ of the lattice position. The table gives ε divided by the sampled maximum, which is a lower bound on the true maximum. A ratio of 1 means the bound is tight.

| patch | ±0.01 Å | ±0.02 Å | ±0.05 Å | networks separately (0.01/0.02/0.05) |
|---|---|---|---|---|
| certifiability-aware | **1.70×** | **1.71×** | **3.64×** | 184 / 455 / 2757× |
| hole-moving light | 12.8× | 27.9× | 130× | 65 / 154 / 824× |
| hole-moving main | 69× | 180× | 1476× | 219 / 562 / 4433× |

For the certifiability-aware patch at ±0.01 Å, the certified ε is 0.369 meV and the sampled maximum is 0.217 meV. This tightness is comparable to the silicon toy in the preprint (1.19/1.44/2.39×). Every ratio is ≥ 1, so no certificate falls below a value that was actually observed.

## The trade-off

Edits that move the hole change the first layer a lot, which leaves large pre-activation shifts dz. The difference relaxation's slack grows with dz, so these edits certify loosely. Edits trained with a penalty on dz over thermal configurations certify tightly, but they leave the hole where it was. A sweep at μ = 0.03 over λ_dz in {0.01, 1e-3, 1e-4, 0} (`nep_si_tradeoff_sweep.csv`) found no setting that did both: the turnover stayed at 1.349–1.351 Å throughout, and single-box ratios ran from 15× to 5830×. The weight-change column in that file uses the old rescaled-weight metric; see the corrections below.

On ±0.1 Å thermal samples, the rms/max energy change was 2.7/9.9 meV for the light patch, 2.5/13.2 meV for the main patch, and 0.42/1.81 meV for the certifiability-aware patch.

## Method addition: a second-order (Taylor) TanhDiff relaxation

Lemma 1 relaxes tanh(z+d) − tanh(z) linearly in d. Its slack is proportional to |d|, so it becomes looser than bounding the two networks separately once the edit is large (188 vs 43 meV on an early fine-tune). The new relaxation expands g(z,d) to second order in both z and d. Its slack depends quadratically on the box widths, however large d is. For each neuron, the tighter of the two relaxations is used, and the interval bounds are intersected. A fuzz test on 2,000 random boxes found no violations. The code is `tanhdiff2.py`, registered with auto_LiRPA as `custom::TanhDiff2`.

## Not done

- The 48-D certificate-2 runs (all 16 first- and second-shell neighbours) were not completed: branch and bound ran out of time and memory in this container.
- The plan left out NEP89, the 4- and 5-body silicon NEPs, and periodic-cell certificates.
- Certificate 2 uses single-site energies relative to the lattice (as in Table 4 of the preprint), not total energies.

## Corrections to numbers I reported earlier

- The weight changes I first quoted (0.19 %, 1.04 %) were computed on rescaled weights and understate the edit. In the nep.txt parameterisation, W0 changes by 4.30 % (light), 22.86 % (main) and 0.09 % (certifiability-aware); w1 changes by ≤ 0.02 %.
- My claim that the auto_LiRPA version caused the earlier ANI looseness was wrong. The preprint's silicon regression reproduces exactly (4.77/11.83 meV).

## Files

- `nep_si_certificates.csv`: every certificate (certificate type, model, domain, r* or ε, boxes, time).
- `nep_si_tradeoff_sweep.csv`: the λ_dz sweep.
- `nep_si_patch_models_and_code.zip`: the three GPUMD-ready patched `nep.txt` files, plus `nep_torch.py` (PyTorch NEP), `nep_cert.py` (dE/dr graph, export), `tanhdiff2.py`, `cert3d.py` (CROWN/branch-and-bound drivers), `run_cert2.py`, `cert2_final.py`, `ft_dz.py` (fine-tuning) and `driver.cpp` (NEP_CPU reference driver). These need auto_LiRPA 0.8.0 from GitHub and the user's `crown_mlip` prototype on the path.
