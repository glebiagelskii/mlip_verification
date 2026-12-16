# Certified quantisation of a production silicon NEP

**Question.** Is a quantised NEP the same potential as the original? The answer here is a proof over a region of configuration space, not an average over a test set.

**Model and transformations.** The published GPUMD silicon potential `Si_2022_NEP4_3body.txt` was quantised five ways after training, network only, with the descriptor coefficients left at full precision:

- **fp16 and bf16:** every network parameter is rounded to that format.
- **int8 per-channel:** symmetric int8 W0, one scale per hidden neuron; w1 per tensor; biases kept. This is the standard post-training recipe.
- **int8 per-tensor:** as above, but one scale for all of W0.
- **int4 per-channel:** as int8 per-channel, with 4-bit integers.

All five quantised models were exported as GPUMD `nep.txt` files. The official NEP_CPU evaluator reproduces my PyTorch evaluation of each to within 5.3e-15 eV. As a sixth variant, **int8 W8A8** also quantises the activations.

**Domain.** The central atom of the diamond lattice (a = 5.431 Å), with its first four neighbours (12-D) or its first 16 neighbours (48-D) each displaced within ±δ Å per coordinate. For scale, the per-coordinate rms thermal displacement of Si is about 0.078 Å at 300 K and 0.113 Å at 600 K (ab initio, from the literature). So ±0.05 Å covers about ±0.64σ at 300 K, and ±0.1 Å about ±1.3σ. In the plan I said ±0.05 Å was roughly 1σ at 300 K; it is less than that.

**Quantity.** I split the site-energy change into a constant offset at the lattice, ΔE(0), which is computed exactly, and the change relative to the lattice, |[Q(u) − Q(0)] − [T(u) − T(0)]|, which is certified. The offset has no effect on forces or dynamics.

![Quantised silicon NEP: certified bounds](nep_si_quant_certificates.png)

(a) At ±0.05 Å in 12-D, the certified bound (filled) and the largest change found by sampling (open) for each scheme. (b) The bound divided by the largest change found, against box size: difference graph with branch and bound (solid) and the two networks bounded separately (dashed).

## Results

### Weight quantisation is certified tightly

Certified bound with the largest sampled change in brackets, in meV, for 12-D boxes:

| scheme | lattice offset | ±0.01 Å | ±0.02 Å | ±0.05 Å | ±0.1 Å |
|---|---|---|---|---|---|
| fp16 | +1.18 | 0.063 (0.018) | 0.165 (0.038) | 0.92 (0.105) | 5.7 (0.21) |
| bf16 | +23.7 | 0.43 (0.17) | 1.14 (0.35) | 6.3 (0.96) | 44 (2.0) |
| int8 per-channel | −5.95 | 1.32 (0.85) | 3.19 (1.72) | 16.6 (4.4) | 250 (9.2) |
| int8 per-tensor | −58.2 | 1.71 (0.51) | 4.29 (1.14) | 27.3 (3.7) | 373 (9.2) |
| int4 per-channel | +704 | 13.3 (10.4) | 45.6 (21.1) | 307 (56) | 3344 (128) |

- **Tightness.** Up to ±0.05 Å, every bound is within 1.3–8.8× of a configuration actually found, against 5–31,000× when the two networks are bounded separately. At ±0.1 Å the ratio rises to 22–41× with the 800-box limit. Each certificate takes about 45 s on 2 CPU cores.
- **48-D (first 16 neighbours, ±0.01 Å).** The bounds are fp16 0.12 meV (5.2×), bf16 0.82 (3.2×), int8 per-channel 2.14 (2.1×), int8 per-tensor 3.44 (4.6×) and int4 26.3 (2.5×), at about 9.5 min each. The 48-D runs for ±0.02 and ±0.05 Å were stopped for time.
- **Soundness check.** Every certified bound is at least as large as the largest change found (minimum ratio 1.29). None is undercut by a real configuration.

### Repulsion radius is preserved

The repulsion radius r* is certified to dE/dr ≤ 0 from r* out to 2.25 Å, with a counterexample within 0.001 Å below it.

| model | 1-D r* (Å) | 2-D r* (Å) |
|---|---|---|
| original | 1.3534 | 1.3534 |
| fp16 | 1.3534 | 1.3534 |
| bf16 | 1.3531 | 1.3540 |
| int8 per-channel | 1.3534 | 1.3534 |
| int8 per-tensor | 1.3546 | 1.3546 |
| int4 per-channel | 1.3336 | 1.3345 |

Quantisation leaves the hole where it is to within the 0.001 Å tolerance, except int4, which moves it inward by 0.02 Å. The original's r* differs slightly from the earlier report (1.3529/1.3542) because I used a different transverse range and tolerance in this run.

### What a test set says, compared with the certificate

The test set was 1,000 independently rattled 64-atom cells per temperature, with Gaussian displacements at the σ above:

| scheme | E/atom RMSE, 300 K (meV) | of which constant shift | max site change minus cell mean | force RMSE (meV/Å) | force max (meV/Å) |
|---|---|---|---|---|---|
| fp16 | 1.11 | 1.11 | 0.25 | 0.60 | 2.1 |
| bf16 | 23.3 | 23.3 | 2.2 | 4.0 | 18.6 |
| int8 per-channel | 6.25 | −6.25 | 8.5 | 6.6 | 33.4 |
| int8 per-tensor | 56.5 | −56.5 | 7.5 | 15.4 | 57.9 |
| int4 per-channel | 700 | 700 | 127 | 63 | 561 |

**The energy RMSE ranks the schemes wrongly.** By that measure, bf16 (23 meV) looks four times worse than int8 per-channel (6 meV). But the bf16 error is almost entirely a constant shift, which matches its lattice offset of 23.7 meV and has no effect on forces. Its configuration-dependent part is smaller than int8's: the certified bound is 6.3 against 16.6 meV at ±0.05 Å, and the force RMSE is 4.0 against 6.6 meV/Å. Separating the exact offset from the certified variation gives the ranking that matters for dynamics.

### Activation quantisation (int8 W8A8) is not certified usefully

This part did not work well.

- **Setup.** Input and hidden activations were quantised per tensor. The input scale was calibrated on 200 rattled cells at 600 K, and the hidden-layer scale is 1/127.
- **The quantised model is poor.** Sampled changes are already 57–69 meV at ±0.01–0.05 Å.
- **The bounds are loose.** Bound propagation cannot relax `round()` usefully, so I treated each rounding error as a bounded perturbation. That is sound, but it adds a worst-case term of Σ|w1q|/254 ≈ 94 meV from the hidden layer, plus 400–670 meV from input rounding.
- **Result.** The bound is 520–800 meV, 9–12× the sampled maximum.
- **Invalid at ±0.1 Å.** There the descriptors can leave the calibrated range, and clipping is not modelled, so that row is not a valid certificate.

Both the model's sampled errors and the loose bound point to activation rounding as the hazard. A tight W8A8 certificate would need a relaxation that handles the rounding step itself, which is future work.

## How this fits the paper

The method works well for deployment edits: small, spread-out weight changes that are not aimed at a particular region. It works poorly for edits aimed at the hole. The repair attempt in `REPORT_nep_si.md` showed the second case, where edits that moved the hole certified only 13–1500× loose.

## Not done or limited

- 48-D certificates exist for ±0.01 Å only.
- Forces were checked only in the test set; there is no force certificate.
- Descriptor coefficients were not quantised.
- GPUMD's own float32 arithmetic was not modelled.
- The test-set cells are independently rattled, not MD snapshots.
- The W8A8 certificate is valid only where the inputs stay inside the calibrated range (±0.01–0.05 Å here).

## Files

- `nep_si_quant_certificates.csv`: energy-change certificates, 12-D and 48-D.
- `nep_si_quant_repulsion_radius.csv`: certified repulsion radii.
- `nep_si_quant_probe.csv`: test-set errors and weight changes.
- `nep_si_quant_W8A8_certificates.csv`: W8A8 certificate with its terms broken down.
- `nep_si_quant_models_and_code.zip`: the five quantised GPUMD `nep.txt` files and the scripts (`quant.py` builds and evaluates the models, `quant_cert.py` runs both certificates, `quant_act.py` handles W8A8, plus the shared certification code from the previous experiment).
