# Spherical Convex-Hull Routing for Simplicial Tensor Contractions

**Xuanguang Li** · Independent Researcher · ORCID: [0009-0002-8165-2184](https://orcid.org/0009-0002-8165-2184) · Preprint DOI: [10.5281/zenodo.25315734](https://doi.org/10.5281/zenodo.25315734)

[![Zenodo Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25315734.svg)](https://doi.org/10.5281/zenodo.25315734)
[![arXiv](https://img.shields.io/badge/arXiv-pending_(cs.LG)-b31b1b.svg)](#citation)
[![Code License: Apache-2.0](https://img.shields.io/badge/Code_License-Apache_2.0-blue.svg)](LICENSE)
[![Paper License: CC BY 4.0](https://img.shields.io/badge/Paper_License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)

Reference Python analytical and PyTorch library (`schr`), piecewise runnable NVIDIA A100-80GB benchmark notebook, and experimental archives for **Spherical Convex-Hull Routing (`SCHR-CP` and `SCHR-Simplicial`)**.

---

## In Plain English: Why Group Routing Matters

Standard AI models built on *Attention Is All You Need* (Vaswani et al., 2017) read text **one pair of words at a time** ($k=2$): every word compares itself individually to every earlier word, like guests whispering across a crowded room ($\mathcal{O}(N^2)$ cost). Because attention only scores pairs directly, multi-word logic—such as binding *"Alice + Bob → Paris"* or solving 3-way parity—has to play multi-layer "telephone." Yet checking every $k$-word combination explicitly via naive higher-order tables explodes as $\mathcal{O}(N^k)$ ($N^4 \approx 6.9 \times 10^{10}$ tuples at $N=512$).

**Spherical Convex-Hull Routing (`SCHR`)** makes $k$-way group routing linear in sequence length while capturing true multi-word interactions. Instead of paying separately for every pairwise wire inside a $k$-word clique ($`k(k-1)/2`$ edges), `SCHR` maps tokens onto a sphere $`\sqrt{m}\mathbb{S}^{m-1}`$ and prices group formation by the width of a single shared geometric "rubber band"—the **convex-hull mean width** $`\overline{W}(S)`$—compressing routing wire cost by **3.29×** at $k=4$. Upgrading naive multiplicative `SCHR-CP` into **`SCHR-Simplicial`** adds role-specific compasses (Cayley $SO(m)$ rotations), a relative-lag clock (Relative-Lag RoPE), and an all-faces safety net $`\prod_{s=1}^{k-1}(1+g_s\odot\tilde{u}_{j_s})-1`$ so 1-way, 2-way, and $`(k-1)`$-way signals compose cleanly without collapsing:

- **Rescues Pure Attention-Free Routing (`-60.5%` PPL):** Replacing standard self-attention across all 12 layers drops validation perplexity by **60.5%** (`236.60` → `93.44` PPL; `-0.9290` nats across 3 seeds at `38M`).
- **Statistically Significant Language Modeling Gain (`p = 0.026`):** A `1:3` `Hybrid SCHR-Simplicial` Transformer beats an iso-parameter `RoPE-MHSA` baseline across 3 seeds (`4.1299 ± 0.0044` vs `4.1630 ± 0.0064` NLL, $p = 0.026$).
- **Stronger Reasoning & 2× Length Extrapolation at GPT-2 Small Scale (`123.6M`):** Zero-shot on OpenAI LAMBADA (`5,153` passages), `Hybrid SCHR-Simplicial` boosts final-word accuracy by **`+16.2%` relative** (`7.98%` vs `6.87%`, $p = 0.0316$) and cuts perplexity on 2× longer documents (512 → 1024 tokens) by **`-29.7%`** (`3.9633` vs `4.3158` NLL).
- **Faster Than FlashAttention (`181.5k–213.3k` vs `157.4k tok/s`):** Eliminating 4D window-unfold HBM traffic together with `torch.compile` surpasses Flash `RoPE-MHSA` throughput on an A100-80GB while cutting FLOPs/token by **15.0%** (hybrid) and **60.1%** (pure) at $N=8192$.

### Plain-English Cheat Sheet for the Math

1. **Normalized Gaussian Mean Width $`\overline{W}(S)`$ & Sudakov–Fernique:** Take $k$ points on a sphere, project them onto 64 random 1D lines, measure the span (`max - min`) on each line, and average those spans. **Sudakov–Fernique** is the theorem proving that this average 1D shadow grows very slowly ($`\sqrt{\log k}`$) compared to adding up all $`\binom{k}{2} \propto k^2`$ pairwise distances.
2. **Cayley $SO(m)$ Role Rotations:** If you pick 3 nearest neighbors to token $`p_i`$ using the same distance metric, all 3 slots fight for the exact same "closest" tokens. Multiplying by a learnable rotation matrix $`R_s = (I + S_s)^{-1}(I - S_s)`$ lets Slot 1 look in one direction on the sphere, Slot 2 in another, and Slot 3 in a third—without stretching vectors off the sphere.
3. **Full Simplicial Complex Factorization:** Multiplying 3 neighbor vectors together ($`u_1 \odot u_2 \odot u_3`$) kills the signal if any one neighbor is near zero. Writing $`(1 + g_1 u_1)(1 + g_2 u_2)(1 + g_3 u_3) - 1`$ algebraically expands into all single vectors ($`u_1, u_2, u_3`$), all pairs ($`u_1 u_2, \dots`$), and the triple ($`u_1 u_2 u_3`$) in one cheap elementwise pass.

---

## Documents & Quickstart

- **Technical Whitepaper:** [paper/schr_whitepaper.pdf](paper/schr_whitepaper.pdf) (also deployed at [https://lixuanguang.github.io/spherical_convex_hull_routing/schr_whitepaper.pdf](https://lixuanguang.github.io/spherical_convex_hull_routing/schr_whitepaper.pdf))
- **Visual Layman Guide (Standalone Companion PDF):** [paper/schr_layman_guide.pdf](paper/schr_layman_guide.pdf) (also linked at [docs/schr_layman_guide.pdf](docs/schr_layman_guide.pdf))
- **Mathematical Proof Companion (Propositions 1–4 Walkthrough PDF):** [paper/schr_proof_companion.pdf](paper/schr_proof_companion.pdf) (also linked at [docs/schr_proof_companion.pdf](docs/schr_proof_companion.pdf))
- **Project Landing Page:** [https://lixuanguang.github.io/spherical_convex_hull_routing/](https://lixuanguang.github.io/spherical_convex_hull_routing/) ([docs/index.html](docs/index.html))
- **GitHub Repository:** [https://github.com/lixuanguang/spherical_convex_hull_routing](https://github.com/lixuanguang/spherical_convex_hull_routing)
- **Runnable A100 Benchmark Notebook:** [schr_simplicial_routing_benchmark.ipynb](schr_simplicial_routing_benchmark.ipynb)

```bash
pip install -e .                                                      # Pure Python >=3.11 stdlib core (add .[torch] for PyTorch layers)
PYTHONPATH=src python3 -W error -m unittest discover -s tests -v      # Verify math, archive schema, & AST standards (26 tests)
PYTHONPATH=src python3 -m schr.applications.reproduce_tables          # Reproduce & verify all published A100 tables (or `schr-reproduce`)
```

---

## Citation

If you use **Spherical Convex-Hull Routing (`SCHR`)**, the `schr` Python library, or our A100 benchmark archives, please cite:

```bibtex
@article{li2026schr,
  title   = {Spherical Convex-Hull Routing for Simplicial Tensor Contractions},
  author  = {Li, Xuanguang},
  year    = {2026},
  month   = {December},
  doi     = {10.5281/zenodo.25315734},
  url     = {https://doi.org/10.5281/zenodo.25315734},
  note    = {Independent Researcher. ORCID: 0009-0002-8165-2184. Software: https://github.com/lixuanguang/spherical_convex_hull_routing}
}
```

---

<details>
<summary><strong>Mathematical Formulation &amp; Architectural Evolution (SCHR-CP &rarr; SCHR-Simplicial)</strong></summary>

1. **Sudakov–Fernique Spherical Calibration (`schr.geometry.SudakovFerniqueCalibrator`):**
   Tokens are projected onto the hypersphere $`\sqrt{m}\mathbb{S}^{m-1}`$ and candidate $k$-tuples $`S = \{p_i, p_{j_1}, \dots, p_{j_{k-1}}\}`$ are priced by directional convex-hull mean width normalized by the exact isotropic projection constant:

   - **Isotropic projection constant:** $`c_m = \exp\!\left(\ln\Gamma\!\left(\frac{m}{2}\right) - \frac{1}{2}\ln\pi - \ln\Gamma\!\left(\frac{m+1}{2}\right)\right)`$
   - **Normalized mean width:** $`\overline{W}(S) = \frac{1}{c_m}\,\mathbb{E}_{u \sim \mathrm{Unif}(\mathbb{S}^{m-1})}\!\left[\max_{p \in S}\langle u, p\rangle - \min_{p \in S}\langle u, p\rangle\right]`$

   By the Sudakov–Fernique Gaussian comparison inequality, pairwise clique cost divided by convex-hull width obeys $`\mathcal{C}_{\mathrm{pair}}(S)/\overline{W}(S) = \Omega(k^2/\sqrt{\log k})`$, calibrating to 1.00× ($k=2$), 2.00× ($k=3$), 3.2885× ($k=4$), and 6.6783× Gaussian / ≈ 6.75× finite $`m=4`$ ($k=6$).

2. **Zero-Unfold `SCHR-CP` (`schr.neural.SphericalHullRouter`):**
   Replaces the $O(B N W r)$ 4D `unfold` materialization (`>2.15 GB`/layer traffic) with direct sequence gathering (`10.58x` lower gather element traffic at $N=512, W=128, A=4, k=4$), while preserving bit-exact equivalence (`fwd max|diff| = 0.0`, `bwd rel diff = 2.52e-5`).

3. **Failure Diagnosis of Naive `SCHR-CP` & Upgrade to `SCHR-Simplicial` (`schr.neural.RoleRotatedSimplicialRouter`):**
   Controlled ablation isolates why all-layer `Pure SCHR-CP` degrades to `5.4663` NLL (`236.60` PPL): slot-symmetric candidate selection coupled with top-face-only Hadamard products $`\bigodot_{s=1}^{k-1} u_{j_s}`$ induces *lower-face and positional blindness*. `SCHR-Simplicial` resolves all four failure modes:
   - **Cayley $SO(m)$ Role Rotations (`schr.geometry.CayleyOrthogonalProjector`):** Isometric role maps $`R_s = (I + S_s)^{-1}(I - S_s)`$ break vertex permutation symmetry without matrix exponentials.
   - **Multi-Scale Causal Log-Lag Spacetime Sweeps:** Selects distinct without-replacement role neighbors via $`\|p_i - R_s p_j\|_{M_a}^2 + \lambda_a \ln(1 + \Delta t)`$.
   - **Translation-Invariant Relative-Lag RoPE:** Rotates each retrieved neighbor $`u_{j_s}`$ into query $i$'s local frame using signed lag $`\Delta t_s = t_{j_s} - t_i`$, preserving $`\langle \mathrm{RoPE}(q, t_i), \mathrm{RoPE}(u, t_j)\rangle = \langle q, \mathrm{RoPE}(u, -(t_i - t_j))\rangle`$ and strict shift invariance ($`t \mapsto t + \Delta`$) beyond training lengths.
   - **Full Simplicial Complex Contraction & Dimension-Invariant Pricing:** Contracts all $`2^{k-1} - 1`$ non-empty faces via $`\prod_{s=1}^{k-1}(1 + g_s \odot \tilde{u}_{j_s}) - 1`$ plus the dedicated $`(k-1)`$-way top parity face, priced with $`\tau\sqrt{4/m}\overline{W}(S_{\mathrm{role}})`$.

</details>

<details>
<summary><strong>Full A100 Empirical Benchmark &amp; Multi-Scale OOD Tables</strong></summary>

### 8-Architecture Iso-Parameter Main Track (`38M` Non-Emb, 3 Seeds, `196.6M` FineWeb-Edu Tokens/Seed)

| Architecture (`RoutingArchitecture`) | Non-Emb Params | Scattered XOR (%) | Val NLL ↓ | Paired ΔNLL (*p*-val) | Val PPL ↓ | Hull W̄(S) ↓ | Wire Ratio |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rope_mhsa` — RoPE-MHSA (Pairwise Baseline) | 37,958,144 | 56.6 ± 3.9 | 4.1630 ± 0.0064 | Baseline | 64.26 ± 0.41 | — | — |
| `dilated_kway` — Dilated Fixed-Window k-Way (All Layers, τ=0) | 38,099,672 | 49.9 ± 0.9 | 4.7351 ± 0.0132 | +0.5722 (*p*=0.000) | 113.89 ± 1.50 | 4.348 | 3.31× |
| `hybrid_dilated_1to3` — Hybrid Dilated Fixed-Window 1:3 (τ=0) | 38,067,254 | 50.1 ± 0.6 | 4.1314 ± 0.0070 | ![-0.0316 (p=0.016)](https://img.shields.io/static/v1?label=&message=-0.0316%20(p%3D0.016)&color=0969da&style=flat-square) | 62.26 ± 0.43 | 4.182 | 3.31× |
| `hybrid_unpriced_1to3` — Hybrid Unpriced Spherical 1:3 (τ=0) | 38,067,254 | 56.6 ± 8.8 | 4.1469 ± 0.0153 | -0.0161 (*p*=0.265) | 63.24 ± 0.97 | 1.553 | 3.29× |
| `hybrid_schr_cp_1to3` — Hybrid SCHR-CP 1:3 (Convex-Hull Priced) | 38,067,254 | 52.8 ± 2.9 | 4.1394 ± 0.0063 | -0.0236 (*p*=0.067) | 62.76 ± 0.40 | 1.437 | 3.29× |
| `pure_schr_cp` — Pure SCHR-CP (All Layers) | 38,099,672 | ![68.3 ± 2.4](https://img.shields.io/static/v1?label=&message=68.3%20%C2%B1%202.4&color=1a7f37&style=flat-square) | 5.4663 ± 0.0115 | +1.3033 (*p*=0.000) | 236.60 ± 2.73 | ![1.301](https://img.shields.io/static/v1?label=&message=1.301&color=1a7f37&style=flat-square) | 3.29× |
| `hybrid_schr_simplicial_1to3` — Hybrid SCHR-Simplicial 1:3 (Role-Rotated Spacetime) | 38,073,551 | 56.8 ± 3.8 | ![4.1299 ± 0.0044](https://img.shields.io/static/v1?label=&message=4.1299%20%C2%B1%200.0044&color=1a7f37&style=flat-square) | ![-0.0331 (p=0.026)](https://img.shields.io/static/v1?label=&message=-0.0331%20(p%3D0.026)&color=1a7f37&style=flat-square) | ![62.17 ± 0.27](https://img.shields.io/static/v1?label=&message=62.17%20%C2%B1%200.27&color=1a7f37&style=flat-square) | 3.453 | 3.25× |
| `pure_schr_simplicial` — Pure SCHR-Simplicial (All Layers, Role-Rotated Spacetime) | 37,829,948 | ![61.0 ± 4.2](https://img.shields.io/static/v1?label=&message=61.0%20%C2%B1%204.2&color=0969da&style=flat-square) | 4.5373 ± 0.0063 | +0.3744 (*p*=0.000) | 93.44 ± 0.59 | 2.259 | 3.27× |

<sub>Color key: ![Best in Column](https://img.shields.io/static/v1?label=&message=Best%20in%20Column&color=1a7f37&style=flat-square) best result per metric &nbsp;·&nbsp; ![Runner-Up Win](https://img.shields.io/static/v1?label=&message=Runner-Up%20Win&color=0969da&style=flat-square) strong secondary gain over baseline</sub>

### 3-Tier Multi-Scale Law & Zero-Shot OOD / Extrapolation (`14.2M` → `85.0M` Non-Emb / `123.6M` Total)

| Scale Tier | Architecture | Non-Emb (Total) | FineWeb NLL ↓ | FineWeb PPL ↓ | WikiText-2 PPL ↓ | LAMBADA Cloze (%) ↑ | 2×-Ctx NLL ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `small_14M` | `rope_mhsa` | 14.2M (33.5M) | 4.7699 | 117.91 | 551.65 | 0.19 | 5.0497 |
| `small_14M` | `hybrid_schr_cp_1to3` | 14.2M (33.5M) | 4.7542 | 116.07 | 548.48 | 0.29 | 5.0044 |
| `small_14M` | `hybrid_schr_simplicial_1to3` | 14.2M (33.5M) | ![4.7267](https://img.shields.io/static/v1?label=&message=4.7267&color=1a7f37&style=flat-square) | ![112.92](https://img.shields.io/static/v1?label=&message=112.92&color=1a7f37&style=flat-square) | ![492.90](https://img.shields.io/static/v1?label=&message=492.90&color=1a7f37&style=flat-square) | ![0.35](https://img.shields.io/static/v1?label=&message=0.35&color=1a7f37&style=flat-square) | ![4.7255](https://img.shields.io/static/v1?label=&message=4.7255&color=1a7f37&style=flat-square) |
| `medium_38M` | `rope_mhsa` | 38.0M (63.7M) | 4.1590 | 64.01 | — | — | — |
| `medium_38M` | `hybrid_schr_cp_1to3` | 38.1M (63.8M) | 4.1363 | 62.57 | — | — | — |
| `medium_38M` | `hybrid_schr_simplicial_1to3` | 38.1M (63.8M) | ![4.1276](https://img.shields.io/static/v1?label=&message=4.1276&color=1a7f37&style=flat-square) | ![62.03](https://img.shields.io/static/v1?label=&message=62.03&color=1a7f37&style=flat-square) | — | — | — |
| `large_85M_gpt2small` | `rope_mhsa` | 85.0M (123.6M) | 3.8653 | 47.72 | 150.42 | 6.87 | 4.3158 |
| `large_85M_gpt2small` | `hybrid_schr_cp_1to3` | 85.0M (123.6M) | 3.9131 | 50.05 | 160.61 | 5.94 | 4.6712 |
| `large_85M_gpt2small` | `hybrid_schr_simplicial_1to3` | 85.0M (123.6M) | ![3.8624](https://img.shields.io/static/v1?label=&message=3.8624&color=1a7f37&style=flat-square) | ![47.58](https://img.shields.io/static/v1?label=&message=47.58&color=1a7f37&style=flat-square) | ![148.57](https://img.shields.io/static/v1?label=&message=148.57&color=1a7f37&style=flat-square) | ![7.98](https://img.shields.io/static/v1?label=&message=7.98&color=1a7f37&style=flat-square) | ![3.9633](https://img.shields.io/static/v1?label=&message=3.9633&color=1a7f37&style=flat-square) |

- **LAMBADA Cloze (`N = 5153`, GPT-2 Small tier):** `7.98%` vs `6.87%` (`+16.2%` relative; Word PPL `721.13` vs `790.21`; two-proportion $z = +2.142, p = 0.0322$ exact / $z = +2.149, p = 0.0316$ rounded).
- **A100-80GB Systems & FLOPs/Token Scaling:** `Hybrid SCHR-CP` (`torch.compile`) hits `213,312 tok/s` (`7.83 GB` VRAM) and `Hybrid SCHR-Simplicial` (`torch.compile`) hits `181,480 tok/s` (`8.70 GB` VRAM) vs Flash `RoPE-MHSA` (`157,420 tok/s`, `7.68 GB` VRAM). At $N=8192$, theoretical forward MFLOPs/token drop from `175.96` (`RoPE-MHSA`) to `149.53` (`Hybrid SCHR-Simplicial`, `-15.0%`) and `70.24` (`Pure SCHR-Simplicial`, `-60.1%`, $O(1)$ in $N$).
- **Higher-Order Relational Trichotomy:** On `2-Key MQAR` (dense associative retrieval), `RoPE-MHSA` achieves `100.0%` vs `Hybrid SCHR-Simplicial` `25.6%` (`Pure SCHR-Simplicial` `23.4%`), while on `Match3` (`mod 97`) all 2-layer models sit near the `50.0%` chance barrier (`49.8%–50.9%`), complementing `Scattered 3-Fold XOR` where `Pure SCHR-CP` (`68.3%`) and `Pure SCHR-Simplicial` (`61.0%`) outperform `RoPE-MHSA` (`56.6%`).

</details>

<details>
<summary><strong>Python Library API (<code>schr</code>) &amp; Repository Layout</strong></summary>

### Installation Options

```bash
pip install -e .             # Pure Python >=3.11 stdlib analytical, geometry, stats, & CLI suite
pip install -e ".[torch]"    # Include PyTorch nn.Module routing layers (schr.neural)
pip install -e ".[notebook]" # Include full A100 training & plotting notebook stack
```

### Python Usage Example

```python
from schr import (
    ArchitectureCostAnalyzer,
    BenchmarkArchiveReader,
    CayleyOrthogonalProjector,
    IsoParameterModelFactory,
    ModelConfig,
    PairedExperimentEvaluator,
    RoutingArchitecture,
    SphericalRouterConfig,
    SudakovFerniqueCalibrator,
)

# Analytical Sudakov-Fernique Gaussian wire ratio at k=4
ratio_k4 = SudakovFerniqueCalibrator.regular_simplex_wire_ratio(4)  # 3.288536

# Exact iso-parameter count verification (matches A100 runs to the integer)
cfg = ModelConfig(
    architecture=RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
    d_model=512,
    n_layers=12,
    n_heads=8,
    router=SphericalRouterConfig(arity=4, place_dim=4, num_sweeps=4, causal_window=128),
)
non_emb = ArchitectureCostAnalyzer.non_embedding_params(cfg)  # 38,073,551

# Verify archived tables and paired statistics
summary = BenchmarkArchiveReader.summarize_main_track(
    "results/schr_master_summary_whitepaper_a100.json"
)
z_lambada = PairedExperimentEvaluator.two_proportion_z_test(
    7.98, 6.87, sample_size=5153, is_percentage=True
)

# Optional PyTorch model construction (raises MissingDependencyError if torch is absent)
model = IsoParameterModelFactory.build(
    architecture=RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
    d_model=512,
    n_layers=12,
    n_heads=8,
)
```

### Directory Structure

```text
├── src/schr/
│   ├── __init__.py                         # Public API exports (__all__)
│   ├── py.typed                            # PEP 561 typed package marker
│   ├── config.py                           # Errors, RoutingArchitecture, validated frozen dataclasses
│   ├── geometry.py                         # SudakovFerniqueCalibrator, CayleyOrthogonalProjector
│   ├── complexity.py                       # ArchitectureCostAnalyzer (params, FLOPs/token, gather ratio)
│   ├── statistics.py                       # PairedExperimentEvaluator, BenchmarkArchiveReader
│   ├── neural.py                           # PyTorch modules + MissingDependencyError guard
│   └── applications/
│       └── reproduce_tables.py             # CLI table & invariant verifier (`schr-reproduce`)
├── tests/unit/
│   ├── test_geometry.py                    # Sudakov-Fernique & Cayley SO(m) / RoPE proofs
│   ├── test_complexity.py                  # Parameter, FLOPs/token, and zero-unfold traffic tests
│   ├── test_statistics_and_archive.py      # Paired t-tests, z-tests, archive schema & OOD tests
│   └── test_standards_conformance.py       # AST engineering-standards & hygiene conformance suite
├── results/                                # A100 schr_*.json checkpoints, LaTeX tables, and PDF/PNG figures
├── paper/                                  # Whitepaper LaTeX source, layman guide, & compiled PDFs
├── docs/                                   # GitHub Pages landing site & Google Scholar Highwire Press PDF
├── schr_simplicial_routing_benchmark.ipynb # Piecewise runnable A100 benchmark notebook
├── .zenodo.json                            # Zenodo software deposit metadata linked to preprint DOI
├── CITATION.cff                            # Software & whitepaper citation metadata
├── LICENSE                                 # Apache License 2.0 (Copyright (c) 2026 Xuanguang Li)
├── pyproject.toml                          # Hatchling package & Ruff/Mypy/Pytest configuration
└── requirements.txt                        # Optional PyTorch/notebook dependencies
```

</details>

<details>
<summary><strong>Research Paper Submission, Zenodo DOI Archival, &amp; Double-Blind Firewall Playbook</strong></summary>

1. **Phase 1 — Hygiene & Metadata Verification:**
   - Confirm `CITATION.cff`, `.zenodo.json`, `pyproject.toml`, and `docs/index.html` all carry `https://github.com/lixuanguang/spherical_convex_hull_routing`, `https://lixuanguang.github.io/spherical_convex_hull_routing/schr_whitepaper.pdf`, ORCID `0009-0002-8165-2184`, and reserved Preprint DOI `10.5281/zenodo.25315734`.
   - Confirm `PYTHONPATH=src python3 -W error -m unittest discover -s tests -v` and `PYTHONPATH=src python3 -m schr.applications.reproduce_tables` pass with zero warnings.
   - Verify `.gitignore` keeps `notes/`, `*defense_guide*`, `*interview_prep*`, and `anonymous_submission/` untracked while `.zenodo.json` remains tracked.
2. **Phase 2 — Zenodo Preprint Publication, Code Archive DOI, & Software Heritage SWHID:**
   - Publish the preprint upload under reserved DOI `10.5281/zenodo.25315734` (`CC BY 4.0`, uploading `paper/schr_whitepaper.pdf` and linking `paper/schr_layman_guide.pdf` if desired as supplementary media).
   - Enable `lixuanguang/spherical_convex_hull_routing` in the Zenodo GitHub integration panel and tag release `v1.0.0` so Zenodo mints the companion software release DOI using `.zenodo.json` (`isSupplementTo: 10.5281/zenodo.25315734`), then trigger a Software Heritage (`archive.softwareheritage.org`) snapshot for an immutable SWHID.
3. **Phase 3 — GitHub Pages & Google Scholar Highwire Press Indexing:**
   - Enable GitHub Pages serving `/docs` on `main` so `https://lixuanguang.github.io/spherical_convex_hull_routing/` and `https://lixuanguang.github.io/spherical_convex_hull_routing/schr_whitepaper.pdf` resolve cleanly over HTTPS.
   - Keep `<meta name="citation_pdf_url">` pointing solely to `https://lixuanguang.github.io/spherical_convex_hull_routing/schr_whitepaper.pdf` alongside `<meta name="citation_doi" content="10.5281/zenodo.25315734">` so Google Scholar indexes the canonical technical manuscript without splitting citation counts.
4. **Phase 4 — arXiv Endorsement & Offline Double-Blind Bundle Firewall:**
   - When submitting to arXiv (`cs.LG` / `cs.CL`), upload the clean LaTeX bundle from `paper/` with `paper/schr_whitepaper.tex` (`\anonymousfalse`), then add the assigned arXiv identifier to `README.md` / `CITATION.cff` / `docs/index.html`.
   - For double-blind peer review, export an isolated **offline** zip inside `anonymous_submission/` (`.gitignored`, never pushed to GitHub) compiled with `\anonymoustrue` and scrubbed of author names, ORCIDs, emails, DOIs, and public repository URLs. Never list target submission venues publicly inside the repository or public landing page.

</details>

---

## Licensing

- **Code (`src/`, `tests/`, `schr_simplicial_routing_benchmark.ipynb`, configuration scripts):** [Apache License 2.0](LICENSE) (`Copyright (c) 2026 Xuanguang Li`).
- **Manuscript text and figures (`paper/schr_whitepaper.pdf`, `paper/schr_layman_guide.pdf`, `paper/schr_proof_companion.pdf`, `docs/schr_whitepaper.pdf`, `results/*.pdf`, `results/*.png`):** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
