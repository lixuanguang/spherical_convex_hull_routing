# Spherical Convex-Hull Routing for Simplicial Tensor Contractions

**Xuanguang Li** · Independent Researcher · [ORCID](https://orcid.org/0009-0002-8165-2184) · [Preprint DOI](https://doi.org/10.5281/zenodo.25315734)

[Paper](paper/schr_whitepaper.pdf) · [Illustrated guide](paper/schr_layman_guide.pdf) · [Proof companion](paper/schr_proof_companion.pdf) · [Project site](https://lixuanguang.github.io/spherical_convex_hull_routing/) · [Benchmark notebook](schr_simplicial_routing_benchmark.ipynb)

**Spherical Convex-Hull Routing (SCHR)** lets a token combine several earlier tokens in one operation. The router selects a few candidate groups from a causal window and uses each group’s geometric spread to adjust its weight.

The strongest language model in the three-seed study used **one SCHR-Simplicial layer for every three attention layers**. At roughly 38M non-embedding parameters, it reached 4.1299 validation nats per token. A fixed-stride hybrid was close at 4.1314. Attention alone reached 4.1630, while replacing all attention layers with SCHR-Simplicial gave 4.5373.

[Quickstart](#quickstart) · [In Plain English](#in-plain-english) · [Results](#results) · [Theory](#theory) · [Citation](#citation) · [Licensing](#licensing)

## Quickstart

From the repository root with Python 3.11 or newer, check the [archived results](results/) and run the tests. These commands use the standard library and do not retrain models.

```bash
PYTHONPATH=src python3 -m schr.applications.reproduce_tables
PYTHONPATH=src python3 -W error -m unittest discover -s tests -v
```

For an editable install, choose one of the following.

```bash
python3 -m pip install -e .              # Analytical API and schr-reproduce CLI
python3 -m pip install -e ".[torch]"     # Also install PyTorch for routing layers
python3 -m pip install -e ".[notebook]"  # Training and plotting dependencies
```

Use the [A100 notebook](schr_simplicial_routing_benchmark.ipynb) to run experiments. The [Python package](src/schr/) includes geometry, cost estimates, statistical checks and neural layers.

<details>
<summary>Python examples for the archive, parameter counts and model construction</summary>

```python
from schr import (
    ArchitectureCostAnalyzer,
    BenchmarkArchiveReader,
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

# Read the archive and compute the unpaired LAMBADA approximation
summary = BenchmarkArchiveReader.summarize_main_track(
    "results/schr_master_summary_whitepaper_a100.json"
)
z_lambada = PairedExperimentEvaluator.two_proportion_z_test(
    411 / 5153, 354 / 5153, sample_size=5153
)
```

With the PyTorch extra installed, build a hybrid model.

```python
from schr import IsoParameterModelFactory, RoutingArchitecture

model = IsoParameterModelFactory.build(
    architecture=RoutingArchitecture.HYBRID_SCHR_SIMPLICIAL,
    d_model=512,
    n_layers=12,
    n_heads=8,
)
```

</details>

## In Plain English

Consider a query token and three earlier tokens. The model can use each neighbor alone, combine any two, or combine all three. Finding useful groups and combining their values are separate problems.

1. **Select neighbors.** Map tokens to points on a sphere. In each sweep, SCHR-Simplicial learns a rotation for each role and accounts for time lag when ranking candidates. The main experiment uses four sweeps and a 128-token window.
2. **Measure spread.** Project the selected points and query onto a line and measure the distance between the two extremes. Average over directions and normalize so that two points give their Euclidean distance. The implementation estimates this mean width with 64 directions. A wider group incurs a larger penalty at a positive price.
3. **Combine values.** SCHR-CP multiplies all three neighbor values elementwise. If one channel is zero in any neighbor, that product vanishes. SCHR-Simplicial encodes relative lags and also keeps contributions from the other subsets. For three gated channel values, $(1+x)(1+y)(1+z)-1$ gives three single terms, three pair products and one triple product.

With fixed window, arity, sweep count and feature dimensions, a routing layer takes linear work in sequence length. The hybrid retains full attention layers with quadratic work.

## Results

### Language modeling

The [main comparison](results/schr_maintrack_master_figure_whitepaper_a100.pdf) used 12 layers, 512-token sequences and 196.6M FineWeb-Edu training tokens per seed. Values are means ± sample standard deviations across seeds 42, 137 and 2026. Lower negative log-likelihood (NLL) and perplexity (PPL) are better.

| Model | Validation NLL | Validation PPL |
| --- | ---: | ---: |
| RoPE-MHSA | 4.1630 ± 0.0064 | 64.26 ± 0.41 |
| Hybrid fixed-stride | 4.1314 ± 0.0070 | 62.26 ± 0.43 |
| Hybrid SCHR-Simplicial | **4.1299 ± 0.0044** | **62.17 ± 0.27** |
| Pure SCHR-CP | 5.4663 ± 0.0115 | 236.60 ± 2.73 |
| Pure SCHR-Simplicial | 4.5373 ± 0.0063 | 93.44 ± 0.59 |

The hybrid SCHR-Simplicial comparison with RoPE-MHSA gave *p* = 0.026 in a two-sided paired t-test across three seeds. That test says little about the much smaller gap to the fixed-stride hybrid. In pure models, perplexity fell by 60.5% from CP to Simplicial. Several components changed together, so this comparison cannot isolate the effect of adding subset products.

<details>
<summary>All eight architectures · paired NLL differences versus RoPE-MHSA and geometric measurements</summary>

| Architecture (`RoutingArchitecture`) | Non-Emb Params | Scattered XOR (%) | Val NLL ↓ | Paired ΔNLL (*p*-val) | Val PPL ↓ | Mean width | Pair sum / width |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rope_mhsa` — RoPE-MHSA (Pairwise Baseline) | 37,958,144 | 56.6 ± 3.9 | 4.1630 ± 0.0064 | Baseline | 64.26 ± 0.41 | — | — |
| `dilated_kway` — Dilated Fixed-Window k-Way (All Layers, τ=0) | 38,099,672 | 49.9 ± 0.9 | 4.7351 ± 0.0132 | +0.5722 (*p*<0.001) | 113.89 ± 1.50 | 4.348 | 3.31× |
| `hybrid_dilated_1to3` — Hybrid Dilated Fixed-Window 1:3 (τ=0) | 38,067,254 | 50.1 ± 0.6 | 4.1314 ± 0.0070 | -0.0316 (p=0.016) | 62.26 ± 0.43 | 4.182 | 3.31× |
| `hybrid_unpriced_1to3` — Hybrid Unpriced Spherical 1:3 (τ=0) | 38,067,254 | 56.6 ± 8.8 | 4.1469 ± 0.0153 | -0.0161 (*p*=0.265) | 63.24 ± 0.97 | 1.553 | 3.29× |
| `hybrid_schr_cp_1to3` — Hybrid SCHR-CP 1:3 (Convex-Hull Priced) | 38,067,254 | 52.8 ± 2.9 | 4.1394 ± 0.0063 | -0.0236 (*p*=0.067) | 62.76 ± 0.40 | 1.437 | 3.29× |
| `pure_schr_cp` — Pure SCHR-CP (All Layers) | 38,099,672 | 68.3 ± 2.4 | 5.4663 ± 0.0115 | +1.3033 (*p*<0.001) | 236.60 ± 2.73 | 1.301 | 3.29× |
| `hybrid_schr_simplicial_1to3` — Hybrid SCHR-Simplicial 1:3 (Role-Rotated Spacetime) | 38,073,551 | 56.8 ± 3.8 | 4.1299 ± 0.0044 | -0.0331 (p=0.026) | 62.17 ± 0.27 | 3.453 | 3.25× |
| `pure_schr_simplicial` — Pure SCHR-Simplicial (All Layers, Role-Rotated Spacetime) | 37,829,948 | 61.0 ± 4.2 | 4.5373 ± 0.0063 | +0.3744 (*p*<0.001) | 93.44 ± 0.59 | 2.259 | 3.27× |


</details>

### Transfer and longer sequences

The [scaling study](results/schr_maintrack_scaling_ood_whitepaper_a100.pdf) used only seed 42. The hybrid SCHR-Simplicial advantage over RoPE-MHSA on in-distribution NLL narrowed from 0.0432 at 33.5M total parameters to 0.0029 at 123.6M. Routing stayed at four sweeps in four dimensions as attention heads increased from six to twelve. The study cannot establish the cause of the narrowing.

At 123.6M total parameters after 262.1M training tokens, the hybrid and RoPE-MHSA respectively achieved the following results.

| Evaluation | Hybrid SCHR-Simplicial | RoPE-MHSA |
| --- | ---: | ---: |
| FineWeb-Edu PPL | 47.58 | 47.72 |
| WikiText-2 PPL | 148.57 | 150.42 |
| LAMBADA exact final word | 411/5,153 (7.98%) | 354/5,153 (6.87%) |
| LAMBADA target-word PPL | 721.13 | 790.21 |
| FineWeb-Edu NLL on the second half of 1,024-token sequences | 3.9633 | 4.3158 |

The longer-context NLL difference corresponds to 29.7% lower perplexity on the second half. On LAMBADA, a pooled two-proportion z-test gives *p* = 0.0322 using counts and 0.0316 using rounded percentages. Both models saw the same passages. This unpaired approximation ignores that dependence, and a paired test would require passage-level disagreements.

<details>
<summary>All three model sizes · seed 42</summary>

| Scale Tier | Architecture | Non-Emb (Total) | FineWeb-Edu NLL ↓ | FineWeb-Edu PPL ↓ | WikiText-2 PPL ↓ | LAMBADA Cloze (%) ↑ | 2×-Ctx NLL ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `small_14M` | `rope_mhsa` | 14.2M (33.5M) | 4.7699 | 117.91 | 551.65 | 0.19 | 5.0497 |
| `small_14M` | `hybrid_schr_cp_1to3` | 14.2M (33.5M) | 4.7542 | 116.07 | 548.48 | 0.29 | 5.0044 |
| `small_14M` | `hybrid_schr_simplicial_1to3` | 14.2M (33.5M) | 4.7267 | 112.92 | 492.90 | 0.35 | 4.7255 |
| `medium_38M` | `rope_mhsa` | 38.0M (63.7M) | 4.1590 | 64.01 | — | — | — |
| `medium_38M` | `hybrid_schr_cp_1to3` | 38.1M (63.8M) | 4.1363 | 62.57 | — | — | — |
| `medium_38M` | `hybrid_schr_simplicial_1to3` | 38.1M (63.8M) | 4.1276 | 62.03 | — | — | — |
| `large_85M_gpt2small` | `rope_mhsa` | 85.0M (123.6M) | 3.8653 | 47.72 | 150.42 | 6.87 | 4.3158 |
| `large_85M_gpt2small` | `hybrid_schr_cp_1to3` | 85.0M (123.6M) | 3.9131 | 50.05 | 160.61 | 5.94 | 4.6712 |
| `large_85M_gpt2small` | `hybrid_schr_simplicial_1to3` | 85.0M (123.6M) | 3.8624 | 47.58 | 148.57 | 7.98 | 3.9633 |

</details>

### Retrieval and reasoning

**Main comparison (Table 1).** On scattered three-bit XOR, pure SCHR-CP reached 68.3%, pure SCHR-Simplicial 61.0% and RoPE-MHSA 56.6%.

**Separate two-layer experiments (Table 2).** In the fixed three-bit XOR sweep at $k=4$ and $m=4$, pure SCHR-CP reached 62.03% and pure SCHR-Simplicial 59.08%. On two-key associative recall (MQAR), RoPE-MHSA reached 100%, hybrid SCHR-Simplicial 25.6% and pure SCHR-Simplicial 23.4%. All models were near chance on modular Match3 (49.8–50.9%).

### Training speed and memory

Measured on one A100-80GB with batch size 16, sequence length 512, 12 layers, hidden size 512 and bfloat16. Direct gathering reads selected neighbors without materializing the full sliding-window tensor.

| Training configuration | Tokens/s | Peak allocated GB |
| --- | ---: | ---: |
| RoPE-MHSA, Flash SDPA | 157,420 | 7.68 |
| Hybrid SCHR-CP, eager unfold | 79,599 | 9.14 |
| Hybrid SCHR-CP, eager gather | 106,408 | 9.18 |
| Hybrid SCHR-CP, compiled gather | 213,312 | 7.83 |
| Hybrid SCHR-Simplicial, eager gather | 75,377 | 11.15 |
| Hybrid SCHR-Simplicial, compiled gather | 181,480 | 8.70 |
| Pure SCHR-Simplicial, eager gather | 29,482 | 21.31 |

Both hybrids exceeded the Flash baseline with `torch.compile` and ran slower in eager mode. The gather check found zero maximum forward difference and a maximum backward difference of $1.86\times10^{-9}$. At 8,192 tokens, **analytical forward costs** were 175.96 MFLOPs/token for RoPE-MHSA, 149.53 for hybrid SCHR-Simplicial and 70.24 for pure SCHR-Simplicial. The throughput measurements above cover 512 tokens only.

## Theory

See the [proof companion](paper/schr_proof_companion.pdf) and [paper source](paper/schr_whitepaper.tex) for derivations.

**1. Geometry.** Normalized mean width equals the distance for two points and half the perimeter for a triangle. For diameter $D>0$ and mean pair distance $\bar d$, the sum of pair distances divided by mean width is at least

```math
\frac{k(k-1)}{2\sqrt{2\pi\log k}}\frac{\bar d}{D}.
```

The dependence on shape matters. The regular-simplex reference at $k=4$ is about 3.29×. This ratio compares geometric costs and gives no runtime guarantee.

**2. Subset products and position.** A factored elementwise product sums all nonempty subsets in $O(kd)$ work per sweep for feature width $d$. At aligned gates a singleton recovers the pairwise RoPE inner product. Shift equivariance requires matching features in full windows of length $W\ge k$, ties broken by relative lag and no absolute position features.

**3. Role rotations and scale.** Cayley transforms of skew-symmetric matrices preserve lengths and orientation. Learned roles may coincide. For fixed arity on a sphere of radius $\sqrt m$ with diameter at least $c\sqrt m$ for fixed $c>0$, multiplying the price by $\sqrt{4/m}$ cancels radial growth. For a learned metric the same argument requires eigenvalues bounded above and away from zero uniformly in dimension. Angular effects remain.

**4. Match3 pair coverage.** Fix a query residue $a_q$ and plant a uniformly chosen pair $H$ among $L$ context positions. Draw one endpoint uniformly and choose the other so the three residues sum to zero modulo $M$. Draw all remaining residues independently and uniformly. Each endpoint individually looks like a uniform distractor. Ranking candidates compares multiple residues and may exploit their dependence.

Let $C$ contain all context pairs inspected together within any of $A$ sweeps, each selecting at most $k-1$ neighbors. **If the designated pair remains uniform given the inspected set and query**, counting gives

```math
\Pr(H\in C\mid C,a_q)=\frac{|C|}{\binom{L}{2}}
\le \min\left\lbrace 1,\frac{A\binom{k-1}{2}}{\binom{L}{2}}\right\rbrace.
```

For $L=16$, $A=4$ and $k=4$, there are 120 possible pairs. Each sweep can inspect all three pairs among three neighbors. Under the uniformity condition, coverage is at most 12/120 = 10%, or 4/120 ≈ 3.3% if each sweep tests only one pair. Repeated pairs reduce coverage.

Lag-only selection with independent randomness satisfies this condition. Equal endpoint marginals alone do not establish it. Other pairs may also solve the query, so designated-pair coverage cannot bound classification accuracy. Discrete neighbor indices block gradients through selection, but differentiable width penalties still provide a gradient path.

## Citation

If you use **Spherical Convex-Hull Routing (`SCHR`)**, the `schr` Python library, or our A100 benchmark archives, please cite the preprint.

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

## Licensing

- **Code (`src/`, `tests/`, `schr_simplicial_routing_benchmark.ipynb`, configuration scripts):** [Apache License 2.0](LICENSE) (`Copyright (c) 2026 Xuanguang Li`).
- **Manuscript text and figures (`paper/schr_whitepaper.pdf`, `paper/schr_layman_guide.pdf`, `paper/schr_proof_companion.pdf`, `docs/schr_whitepaper.pdf`, `results/*.pdf`, `results/*.png`):** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## Contributor notes

<details>
<summary>Repository layout</summary>

- [src/schr/](src/schr/) contains the geometry, neural layers, cost models, statistics and [archive CLI](src/schr/applications/reproduce_tables.py).
- [tests/unit/](tests/unit/) checks geometry, model costs, archives and repository conventions.
- [results/](results/) holds JSON records, LaTeX tables and figures from the [benchmark notebook](schr_simplicial_routing_benchmark.ipynb).
- [paper/](paper/) contains manuscript sources and PDFs. [docs/](docs/) serves the project site and public PDF copies.

</details>

<details>
<summary>Release, archival and anonymous review checklist</summary>

1. Run the [quickstart checks](#quickstart). Verify the author, ORCID, repository URL and preprint DOI across [CITATION.cff](CITATION.cff), [.zenodo.json](.zenodo.json), [pyproject.toml](pyproject.toml) and [site metadata](docs/index.html).
2. Use Zenodo record `10.5281/zenodo.25315734` for the CC BY 4.0 preprint. For software releases, enable the Zenodo GitHub integration before tagging, link the software DOI to the preprint with `isSupplementTo`, and record the Software Heritage snapshot identifier.
3. Serve GitHub Pages from `main` under `/docs`. Check that `citation_pdf_url` points to the [hosted paper](https://lixuanguang.github.io/spherical_convex_hull_routing/schr_whitepaper.pdf) and `citation_doi` matches the preprint.
4. For arXiv, compile the public source with `\anonymousfalse` and add the assigned identifier to the README, citation file and site. For anonymous review, compile with `\anonymoustrue`, remove identifying metadata and links, and keep the ZIP offline in the ignored `anonymous_submission/` directory.

</details>
