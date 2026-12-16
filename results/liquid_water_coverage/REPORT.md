# Can boxes in descriptor space cover held-out liquid-water environments?

**Answer: yes, per atom, and easily — but only with few, large boxes, and almost never for every atom of a frame at once.**

![Box coverage on held-out liquid water](box_coverage.png)

**Figure.** (a) Fraction of held-out atomic environments (2 independent replicas, 80 frames: 5,120 O and 10,240 H) inside the box of the cluster they are assigned to, against the number of clusters K; solid O, dashed H; no margin. (b) Box size: median half-width over principal components, in units of each component's standard deviation, occupancy-weighted over clusters; O only. (c) Fraction of held-out frames in which all 192 atoms are inside, at K = 1, against a margin added to every box face. Descriptors: Behler–Parrinello symmetry functions with 40 or 104 functions per atom (6 Å cosine cutoff), and ANI-2x AEVs (128 active components).

## Data
- Liquid water, 64 H₂O in a 12.43 Å periodic box (0.997 g/cm³), 300 K, BAOAB Langevin (γ = 2 ps⁻¹), forces from one ANI-2x member (TorchANI 2.16). H mass 4 amu with a 1 fs step; the classical configurational distribution does not depend on mass.
- 7 independent replicas from different random starts: replica 0 (15 ps, 60 frames) and 6 replicas of 3 ps equilibration + 10 ps production (40 frames each), one frame every 0.25 ps. Energies −2079.3 to −2079.4 eV per molecule; temperatures 286–317 K at the printed checkpoints.
- **Split, fixed before any test:** PCA and k-means on replicas 0, 101, 102 (8,960 O, 17,920 H environments); box limits from replicas 103, 104 (5,120 O, 10,240 H); test on replicas 105, 106 (5,120 O, 10,240 H). A seventh new replica (107) was not used.
- Statistical inefficiency of the leading principal components: 3.2–6.4 frames (0.8–1.6 ps), used to discount N in the coverage guarantee.

## Effective dimension (principal components for 90 / 99 / 99.9% of variance)
| descriptor | O raw | H raw | O standardised | H standardised |
|---|---|---|---|---|
| BP-40 | 1 / 7 / 14 | 1 / 7 / 16 | 5 / 14 / 23 | 6 / 16 / 23 |
| BP-104 | 1 / 11 / 24 | 1 / 13 / 28 | 13 / 30 / 44 | 15 / 32 / 46 |
| ANI-2x AEV | 8 / 29 / 48 | 13 / 39 / 65 | 26 / 64 / 91 | 32 / 77 / 104 |

BP-104 values are from replica 0 (every 4th frame). The ANI numbers reproduce the earlier 1.2 ps run's exactly. BP-104 sits between BP-40 and ANI, so the three give a ladder of effective dimension.

## Results
1. **One box per element covers held-out environments:** at K = 1, 96.7–99.1% of held-out atoms fall inside, for every descriptor and element. The earlier 0% came from small boxes around individual points, not from descriptor space as such.
2. **The distribution-free guarantee holds but is loose:** at K = 1 it promises at most 5.1–21.5% outside; observed 0.9–3.3%. No row of the table violates it.
3. **Clustering is not the route to small boxes.** Coverage falls to 80.6–93.7% at K = 8 and 7.7–39.7% at K = 128, while the median half-width only falls from 4.4–6.2 to 2.0–2.2 standard deviations (O). Liquid-water environments form one broad cloud rather than separable families.
4. **Whole-frame coverage is poor.** With 192 atoms, a 1–3% per-atom miss rate leaves only 3.8–17.5% of frames with every atom inside at K = 1; a 2-s.d. margin raises this to 59% (ANI), 80% (BP-104) and 96% (BP-40), at the cost of bigger boxes.

## What it means for the certification step
- Domains for a liquid are about ±4–6 standard deviations per principal component in 40–128 dimensions. Tightness has to come from branch-and-bound tiling inside a few such boxes (with difference propagation for edits), not from many small clusters.
- A certificate cannot require every atom inside. Per-atom bounds add, so certify a tight core box (ε_in) and a larger outer box (ε_out): |ΔE| ≤ N_in·ε_in + N_out·ε_out, with N_out a few percent of atoms. Runtime monitoring then counts atoms outside rather than voiding the certificate.
- Higher effective dimension (ANI) costs coverage at every K and margin, as expected.

## Caveats
- One temperature (300 K), one density, a 64-molecule cell; 2 held-out replicas (80 frames).
- The guarantee treats atoms within a frame as independent; they are not, so the true effective N is smaller. Empirical held-out coverage is the direct measure.
- Replica 0 was run with the batched code and the other replicas one at a time in float32 (forces agree with float64 to ~1e-4 eV/Å).
- **TorchANI 2.16 issue found on the way:** batched periodic calls give wrong energies for every structure after the first (−2072.78 eV/molecule against −2078.8 eV when evaluated alone). Evaluate periodic frames one at a time.

Files: `coverage_vs_K.csv` (every K, margin, descriptor and element), `box_coverage.png`, `md_one.py` (MD script).
