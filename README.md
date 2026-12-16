# Probes to Proofs

**Certifying holes, fixes and edits in machine-learned interatomic potentials**

Gleb Iagelskii · University of Cambridge

[Method](#method-adapting-neural-network-verification) · [Workflow](#2-a-verification-aware-model-lifecycle) · [Experiments](#selected-results) · [Reproducibility](#reproducibility)

## About this repository

This repository investigates **formal verification as a complement to empirical validation of machine-learned interatomic potentials (MLIPs)**. It contains research code, model implementations, edited weights and experiments for certifying physical properties of learned potentials and bounding the consequences of model modifications.

The approach adapts CROWN [1] and its generalisation to computational graphs, auto_LiRPA [2], to atomistic machine learning, with demonstrations on Behler–Parrinello, ANI-2x and silicon NEP potentials.

> **Research status:** manuscript in preparation. This is an exploratory research prototype, not a production verifier. Results have not yet been independently reviewed or reproduced.

## 1. Why formal verification?

MLIPs are validated through test-set errors, energy scans and molecular-dynamics stability tests. Finite sampling cannot establish that a property holds everywhere in a continuous configuration domain: narrow holes in a learned repulsive wall can go undetected, and changes introduced by fine-tuning or quantisation can escape empirical tests.

<p align="center">
  <img src="figures/motivation.png" alt="Empirical validation misses a narrow hole in an LJ-like potential; formal verification identifies a counterexample" width="100%">
</p>

*Figure 1. Probing versus proving. A short-range hole in an LJ-like potential. A positive energy derivative within the intended repulsive interval falsifies repulsive monotonicity.*

Formal verification asks a different question: can a property be established for every configuration in a stated domain, or can a concrete counterexample be found?

### Method: adapting neural-network verification

CROWN [1] was developed for neural-network robustness certification: its linear relaxations bound network outputs over sets of inputs rather than at individual points. auto_LiRPA [2] extends this to general computational graphs.

Here, MLIP energies and directional derivatives are written as computational graphs, and CROWN, interval bound propagation (IBP) and branch-and-bound reason over continuous configuration domains. Two tasks organise the work.

**Property verification.** Given a potential and a domain $\mathcal D$, establish a physical property throughout it, for example short-range repulsion along a compression path or an energy floor over a local configuration box:

$$\frac{\partial E}{\partial r}\leq 0,\qquad r\in[r_*,r_{\max}]$$

$$E(x)\geq E_{\min},\qquad \forall x\in\mathcal D.$$

**Differential verification.** Given two potentials, bound the maximum change in their predictions over a domain:

$$\sup_{x\in\mathcal D}|E_A(x)-E_B(x)|\leq\varepsilon.$$

Rather than bounding the two networks independently and subtracting, the implementation exploits their shared structure and propagates hidden-layer differences directly. For the silicon NEP this includes first- and second-order relaxations of differences of tanh activations.

## 2. A verification-aware model lifecycle

Verification can be built into the development and deployment of an MLIP: detect a pathology, repair it, verify the repaired property, and bound the consequences of later transformations such as quantisation.

<p align="center">
  <img src="figures/workflow.png" alt="Illustrative workflow from original potential through repair and quantisation, with property and differential certificates" width="100%">
</p>

*Figure 2. Illustrative verification-aware workflow. Repulsion certificates apply only on the specified short-range interval. Energy-deviation bounds apply on the stated domain B and compose by the triangle inequality when they share that domain. The schematic does not imply that every stage was certified globally or demonstrated in a single end-to-end experiment.*

### Intended use

For researchers reproducing the experiments or developing verification methods for MLIPs:

1. Select a potential (or pair of potentials) and a configuration domain.
2. Define the property or maximum permissible deviation.
3. Construct the energy, derivative or difference graph.
4. Compute bounds, refining the domain where necessary.
5. Report a certificate, a counterexample, or an inconclusive result within the computational budget.

These guarantees complement, rather than replace, validation against reference data: agreement between two models does not establish that either is physically accurate.

## 3. The landscape of verification problems

Two axes organise the programme: the scope of the configuration domain, and the relationship between the networks compared. The experiments progress from paths to local configuration boxes, and from single networks to quantised, fine-tuned and independently trained pairs.

<p align="center">
  <img src="figures/landscape.png" alt="Taxonomy of MLIP verification problems by domain scope and relationship between models" width="100%">
</p>

*Figure 3. Taxonomy of verification problems. Blue cells: demonstrated in this work; dashed cells: open problems. Demonstrations are restricted to their individual models, properties and domains.*

**Why dissimilar models are harder to certify.** Differential bounds propagate the difference between two networks' hidden activations, so their slack grows with how far those activations diverge on the domain. Quantisation perturbs every weight slightly and certifies within about 1–9× of the largest change found; fine-tunes that reshape the potential inside the domain certify 13–1500× loosely; independently trained networks share no hidden structure, leaving only separate bounds, which are loose even for near-identical models. Larger domains widen every bound, so tightness falls along both axes of Figure 3.

### Selected results

| Verification task | Demonstration | Reported result |
| --- | --- | --- |
| Detecting holes | Toy Behler–Parrinello model | A planted 0.006 Å-wide fault is falsified despite grids up to 41³ missing it. |
| Short-range repulsion | Silicon NEP | Certified radius of 1.3529 Å along a 1-D path, with a counterexample within 0.001 Å. |
| Targeted repair | ANI-2x water | Certified 1-D O–H repulsion radius moves from 0.529 Å to 0.421 Å for one fine-tuned model. [Report](results/ani_water_patch/REPORT.md) |
| Certifying quantisation | Silicon NEP | Median bound-to-largest-found deviation ratios of 1.04–1.13 along compression-path segments, depending on quantisation scheme. [Report](results/nep_si_quantisation/REPORT.md) |
| Comparing independent models | ANI-2x ensemble members | Four model pairs agree to certified tolerances of 3–13 meV along the O–H stretch over 0.80–1.20 Å. |

Experimental settings and further results are in the [experiment reports](results/).

### Scope and limitations

The demonstrations concern specified paths and local configuration boxes, not universal physical correctness or whole-ensemble guarantees. Local silicon certificates concern site energies with nearby neighbours displaced, not arbitrary periodic cells; derivative certificates concern specified paths. Tightness can deteriorate substantially with domain size and edit magnitude. Numerical soundness, including floating-point precision, and independent reproduction need further work before production use.

### Outlook

- **Equivariant and message-passing MLIPs** (e.g. MACE): extending the graphs and relaxations to tensor-product layers and longer receptive fields.
- **Repairs certifiable by construction:** additive physics terms (e.g. ZBL repulsion) or localised edits whose effect outside the target region is provably small.
- **Global statements:** proving the absence of holes for all configurations below a radius, which is possible in principle with explicit repulsion but not yet tractable.

## Reproducibility

| Directory | Contents |
| --- | --- |
| [`code/prototype_bp_ani/`](code/prototype_bp_ani/) | Toy Behler–Parrinello and ANI-2x experiments, verification helpers and two-model comparisons. |
| [`code/nep_silicon/`](code/nep_silicon/) | PyTorch NEP implementation, derivative graphs, differential relaxations, fine-tuning and quantisation experiments. |
| [`models/`](models/) | Patched and quantised silicon NEP weights. |
| [`results/`](results/) | Experiment reports, numerical results and figures. |
| [`figures/`](figures/) | Research illustrations. |
| [`environment/`](environment/) | Recorded computational environment. |

The experiments use Python 3.13, PyTorch, TorchANI, ASE and auto_LiRPA 0.8.0, which must be installed from source (GitHub) rather than PyPI; see [`requirements.txt`](requirements.txt) and the full lock in `environment/`. The original silicon potential (`Si_2022_NEP4_3body.txt`, GPUMD), the NEP_CPU source and ANI-2x weights are not redistributed and must be obtained separately. Some scripts assume the original workspace layout and need path adjustments to run elsewhere.

## References

1. Zhang, H., Weng, T.-W., Chen, P.-Y., Hsieh, C.-J. & Daniel, L. (2018). [Efficient Neural Network Robustness Certification with General Activation Functions](https://arxiv.org/abs/1811.00866). *NeurIPS 2018*. (CROWN)
2. Xu, K. et al. (2020). [Automatic Perturbation Analysis for Scalable Certified Robustness and Beyond](https://arxiv.org/abs/2002.12920). *NeurIPS 2020*. ([auto_LiRPA](https://github.com/Verified-Intelligence/auto_LiRPA))

## Acknowledgements and licensing

This research builds on auto_LiRPA, GPUMD, NEP_CPU, TorchANI and ASE. Code weas developed with the assistance of Claude (Anthropic), used as a coding agent.

No repository licence has yet been selected. The patched and quantised models in `models/` derive from a potential distributed with GPUMD; check its licence before redistributing them.
