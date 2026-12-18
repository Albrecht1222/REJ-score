# REJ-score

Experimental code for *Causal Discovery with Exponential Noise Models on Riemannian Manifolds*.

[Installation](#installation) · [Quick start](#quick-start) · [Synthetic experiments](#synthetic-experiments) · [Real-world data](#real-world-data) · [Figures and Table 1](#reproducing-the-figures-and-table-1) · [Resuming a run](#resuming-a-run)

## Overview

How does a candidate graph's score change when we add a spurious parent, remove a true parent, or reverse an edge? The five experiments in Section 4 isolate these comparisons. Three use simulated data on the unit sphere. In the two applications, the experimental design supplies a reference direction for virtual sound localization and reference parent sets for a physical light tunnel.

In the **Riemannian Exponential Noise Model (RiemENM)**, the parents of a node determine a point on its response manifold. The model transports a noise vector from a fixed tangent space to that point and applies the exponential map. To score a candidate graph, we reverse these operations and compare the resulting residuals in a common tangent space for each node.

Section 3.1 defines the **residual entropy–Jacobian score (REJ-score)** for a directed acyclic graph $\mathcal{G}$ with mechanisms $\mathbf{f}$. Combining Equations (3.4) and (3.5) gives

$$
\mathrm{REJ}_{\lambda}(\mathcal{G};\mathbf{f}) = \sum_{j=1}^{p} \left\{ h(R_j) - \mathbb{E}\!\left[\log J_{f_j}(U_j,X_j)\right] + \lambda \lvert\mathbf{PA}_j\rvert \right\}.
$$

Here $U_j$ collects the values of the parents $\mathbf{PA}_j$, $h(R_j)$ is the differential entropy of the transported residual, and $J_{f_j}$ accounts for the change in volume under the residual map. Each edge incurs a penalty $\lambda$. **Lower scores are preferred.** When the other mechanisms remain fixed, adding or deleting an edge changes only the contribution of its child. Algorithms 1 and 2 describe the kernel smoother and the cross-fitted score.

## Repository structure

| Path | Contents |
| --- | --- |
| [`kernel_regression.py`](kernel_regression.py) | Kernel Fréchet regression under squared geodesic loss |
| [`Ablation_Study/`](Ablation_Study/) | Three simulation entry points and [shared code](Ablation_Study/syn_s2_common.py) for sampling, cross-fitting, scoring and checkpoints |
| [`Sound_Localization/`](Sound_Localization/) | [Input manifest](Sound_Localization/input_manifest.csv), [spherical geometry](Sound_Localization/geometry.py), [fitted models](Sound_Localization/models.py), [direction scores](Sound_Localization/scoring.py) and plots |
| [`lt_malus_v1/`](lt_malus_v1/) | [Sensor calibration and parent sets](lt_malus_v1/data.py), [local scores](lt_malus_v1/scoring.py) and comparisons by light-source condition |
| [`real_data_baselines/`](real_data_baselines/) | Shared [KCDC kernels and embedding norms](real_data_baselines/kcdc.py) and [Huang's CV likelihood](real_data_baselines/huang.py) |
| [`requirements.txt`](requirements.txt) | Pinned direct dependencies for CPU runs |

## Installation

Run all commands from the repository root (the directory containing `kernel_regression.py`). Use the same shell for activation and execution. The reference environment uses Python 3.12.10 on Windows.

### CPU setup

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux or macOS with Bash or Zsh**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The default NumPy backend runs all five experiments. The pinned direct dependencies are Geomstats 2.8.0, NumPy 2.3.5, SciPy 1.18.1, Matplotlib 3.11.2 and threadpoolctl 3.8.0. See the [Python virtual environment guide](https://docs.python.org/3.12/library/venv.html) for other shells.

### Optional CUDA support

For the three synthetic experiments, install a compatible CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) separately. Select the Geomstats backend **before starting Python**. The following PowerShell commands run one simulation and restore the NumPy backend.

```powershell
$env:GEOMSTATS_BACKEND = "pytorch"
python -m Ablation_Study.syn_wpa_S2_p_8_n_500 --run-id cuda-check --device cuda --workers 1 --stop 1
$env:GEOMSTATS_BACKEND = "numpy"
```

In Bash or Zsh, prefix the Python command with `GEOMSTATS_BACKEND=pytorch` to set it for that process only. CUDA requires `--workers 1`. Use distinct run IDs for CPU and CUDA.

## Quick start

Run one wrong-parent addition simulation on the CPU. This example generates its own data.

```shell
python -m Ablation_Study.syn_wpa_S2_p_8_n_500 --run-id quick-start --workers 1 --stop 1
```

Open `outputs/syn_wpa_S2_p_8_n_500/quick-start/summary.csv`. Each of the four rows describes one scoring method and should report `simulations = 1`. The accompanying `wpa_error_rate_boxplot.pdf` is marked as a diagnostic plot. The manuscript uses 100 simulations.

All five entry points accept `-h` or `--help`. Use a positive integer for `--workers`. Reduce it if memory is limited. **Reusing a synthetic run ID without `--resume` replaces the entire run directory on success.**

## Synthetic experiments

Each simulation uses 500 observations on $S^2$ per node, double precision and natural logarithms. For estimated mechanisms, five outer folds separate fitting from scoring. Within each outer training set, three inner folds select the Gaussian kernel bandwidth by prediction error. The Kozachenko–Leonenko entropy estimator uses the distance from each held-out residual to its fifth nearest neighbor in the same fold.

### Parent Addition and Deletion

Section 4.1 and Supplement S5.1 describe both tasks. The two scripts independently generate the same 100 graphs, observations and folds from matching simulation IDs. Either task can run first.

#### Wrong Parent Addition (WPA)

[WPA entry point](Ablation_Study/syn_wpa_S2_p_8_n_500.py) · Figure 1, left panel

```shell
python -m Ablation_Study.syn_wpa_S2_p_8_n_500 --run-id wpa
```

Each simulation generates an eight-node graph with maximum in-degree three. WPA adds one spurious edge at a time, preserving acyclicity and the in-degree bound.

#### Correct Parent Deletion (CPD)

[CPD entry point](Ablation_Study/syn_cpd_S2_p_8_n_500.py) · Figure 1, right panel

```shell
python -m Ablation_Study.syn_cpd_S2_p_8_n_500 --run-id cpd
```

CPD removes one true edge at a time.

#### Scoring both tasks

Both tasks compare each edited graph with the true graph on the same observations. All four scores share the fitted mechanisms and cross-validation folds. The penalty is $\lambda=1/\sqrt{500}$ when included.

| Method | Residual entropy | Jacobian correction | Edge penalty |
| --- | :---: | :---: | :---: |
| Full REJ | Yes | Yes | Yes |
| No Jacobian | Yes | No | Yes |
| No penalty | Yes | Yes | No |
| Entropy Only | Yes | No | No |

For each edit, compute $\Delta=\mathrm{score}(\mathcal{G}_{\mathrm{edited}})-\mathrm{score}(\mathcal{G}_{\mathrm{true}})$. An error occurs when $\Delta < -10^{-8}$ nats. Ties remain in the denominator and contribute zero errors. Each point in the boxplot is one simulation's error rate. The reported mean weights simulations equally, even when they have different numbers of eligible edits.

### Edge Reversal

[Edge reversal entry point](Ablation_Study/syn_rev_S2_p_2_n_500.py) · Section 4.2 · Supplement S5.2 · Figure 2

```shell
python -m Ablation_Study.syn_rev_S2_p_2_n_500 --run-id rev
```

For each scenario, the script runs 100 simulations of 500 pairs on $S^2\times S^2$. The two cap centers for $X$ lie at angular offsets $\pm a$ and those for $Y$ at $\pm b$ radians. Each cap has radius 0.08 radians. The parameter $\eta$ controls how the radial distribution of $X$ varies between caps. Matched simulations share base random draws and folds across scenarios. Table S5.1 gives the population score gaps. The diamonds in Figure 2 mark the Full REJ population gaps of 0.020676 nats in S1 and S2 and zero in S3.

| Scenario | $a$ | $b$ | $\eta$ | Interpretation |
| --- | ---: | ---: | ---: | --- |
| S1 | 0.65 | 0.18 | 0.35 | $X\to Y$, wider separation for $X$ |
| S2 | 0.18 | 0.65 | 0.35 | $X\to Y$, wider separation for $Y$ |
| S3 | 0.65 | 0.18 | 0 | Both directions admit independent noise |

Compare Full REJ and No Jacobian using known centers (`oracle`) and kernel Fréchet regression (`kernel_frechet`). Each graph has one edge, so the penalties cancel. The score gap is

$$
D=\mathrm{score}(Y\to X)-\mathrm{score}(X\to Y).
$$

Values above $10^{-8}$ favor $X\to Y$, values below $-10^{-8}$ favor $Y\to X$, and the remaining values are ties. In S3, interpret the two rates as directional preferences because the model is reversible.

### Shared command-line arguments

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `--run-id` | String | Required | Directory name under `outputs/<experiment>/`. Start with a letter or digit and use ASCII letters, digits, underscores or hyphens. |
| `--start` | Integer | `1` | First simulation ID, inclusive. |
| `--stop` | Integer | `100` | Last simulation ID, inclusive. Use `1 ≤ start ≤ stop ≤ 100`. |
| `--device` | Choice | `cpu` | Use `cpu` with NumPy or `cuda` with PyTorch. |
| `--workers` | Integer | `20` on CPU, `1` on CUDA | Number of worker processes. Use `1` for serial execution. |
| `--details` | Flag | Off | Retain configuration, logs, checkpoints and detailed tables. |
| `--resume` | Flag | Off | Verify and continue a compatible detailed run with the same ID. |
| `--diagnostic-plot` | Flag | Off | For incomplete detailed runs, export the figure and associated summaries with a `diagnostic_` prefix. |

## Real-world data

Download the data for the application you want to run. The repository excludes raw data and generated results. Keep the original CSV contents and row order.

Both applications compare three scores on the same training and evaluation samples. Each method favors the lower score. For two scores $S_1$ and $S_2$, a difference of at most $\tau$ in absolute value counts as a tie.

| Method | Tolerance $\tau$ |
| --- | --- |
| Full REJ | $10^{-8}$ nats |
| KCDC and KCDC (parent-set adaptation) | $10^{-12}$ in variance units |
| Huang's CV likelihood | $10^{-10}\max(1,\lvert S_1\rvert,\lvert S_2\rvert)$ |

[Huang's CV likelihood](https://pmc.ncbi.nlm.nih.gov/articles/PMC6123020/) scores a local model by its held-out negative log-likelihood. The [implementation](real_data_baselines/huang.py) treats each node as one feature block, computes Gaussian kernel widths and centering statistics on the training sample, and uses a width factor of 6, $\alpha=0.1$ and $\gamma=0.001$. Both KCDC implementations use [regularized conditional mean embeddings](real_data_baselines/kcdc.py) with $\eta=10^{-3}$.

### Virtual Sound Localization

[Sound localization entry point](Sound_Localization/real_sound_localization.py) · Section 4.3 · Supplement S5.4 · Table 1, Panel A

1. Download `Data.zip` from the [Steadman et al. Zenodo record](https://zenodo.org/records/2594832) and extract it.
2. Copy the four group directories from inside `Data/` directly into `dataset/sound_localization/`. Preserve spaces, capitalization and leading zeros in listener IDs. For example, the first file in the [input manifest](Sound_Localization/input_manifest.csv) should be at `dataset/sound_localization/Active Listening/0001/IE_0001_Evaluation_19-12-2016_15-40-01.csv`.
3. Leave the manifest in `Sound_Localization/`. The [loader](Sound_Localization/data.py) checks the row counts and SHA-256 digests of **all 116 files** before selecting an analysis. Extra files are ignored. If a digest differs, restore the original CSV from the archive. Even changing line endings changes the digest.

The reference direction is $X\to Y$, from the target direction to the listener's response. Both variables are unit vectors on $S^2$. The [direction scores](Sound_Localization/scoring.py) compare the two orientations as follows.

- **Full REJ** adds the root and conditional scores for each orientation. The edge penalties cancel.
- **Kernel Conditional Deviance for Causal Inference (KCDC)** computes the variance of conditional mean embedding norms across the held-out inputs. The two directions share a Gaussian kernel width estimated from the pooled training vectors.
- **Huang's CV likelihood** uses one three-coordinate block for each direction vector. With $\ell$ denoting the local loss, the forward score is $S_F=\ell(X\mid\varnothing)+\ell(Y\mid X)$ and the reverse score is $S_R=\ell(Y\mid\varnothing)+\ell(X\mid Y)$.

| Analysis | Fitting and evaluation | Full REJ entropy order |
| --- | --- | ---: |
| `primary` | Fit on 12 listeners and make one decision for each of 24 other listeners. The first evaluation file for each listener contributes 36 trials with `HRTF Index = 6`, three per target region. | $k=2$ |
| `blocks` | Fit on one training block and evaluate on the next for the same listener and day. Of 80 files, 78 form 26 complete three-block days, giving 52 pairs from nine listeners. | $k=32$ |

Run both analyses to obtain the two rows of Table 1, Panel A.

```shell
python -m Sound_Localization.real_sound_localization --analysis all
```

To run only the held-out listener analysis or only the successive training block analysis, use the corresponding command below.

```shell
python -m Sound_Localization.real_sound_localization --analysis primary --output-dir outputs/sound-primary
python -m Sound_Localization.real_sound_localization --analysis blocks --output-dir outputs/sound-blocks
```

For a short diagnostic run, score the first listener and the first block pair in a separate directory.

```shell
python -m Sound_Localization.real_sound_localization --analysis all --diagnostic --details --output-dir outputs/sound-check
```

A decision is correct only when $S_R-S_F>\tau$. Reverse decisions, ties and unscorable cases all count as errors. The primary analysis weights the 24 held-out listeners equally. In the block analysis, `error_count` counts errors across 52 pairs, while `error_rate` averages the nine listeners' individual error rates. Eight listeners contribute six pairs each and one contributes four.

Only Full REJ uses the neighbor order `k`. The other methods leave that field blank. With `--details`, `direction_scores.csv` reports both scores, their difference, the tolerance and the decision. For Huang's CV likelihood, it also reports the four local losses and the two kernel widths.

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `--analysis` | Choice | `all` | Select `primary`, `blocks` or `all`. |
| `--output-dir` | Path | `outputs/real_sound_localization` | Destination for the selected analyses. |
| `--workers` | Integer | `12` | Maximum concurrent block pairs. The primary fit runs in the main process. |
| `--details` | Flag | Off | Add input audits, pair assignments, scores, fit diagnostics, comparisons, direction plots and `run_config.json`. The summary reports `strict_correct_rate` and `coverage_rate` in place of the compact error columns. |
| `--diagnostic` | Flag | Off | Score only the first unit of each selected analysis, keeping its full training sample. Requires a different output directory and skips bootstrap intervals. |

### Causal Chambers Light Tunnel

[Light tunnel entry point](lt_malus_v1/run_parent_edits.py) · Section 4.4 · Supplement S5.5 · Figure 3 and Table 1, Panel B

Download the ZIP file under **Download** on the [Causal Chambers `lt_malus_v1` dataset page](https://github.com/juangamella/causal-chamber/tree/main/datasets/lt_malus_v1). Place the 12 condition CSVs directly under `dataset/lt_malus_v1/`, or pass the directory containing them to `--data-dir`. Each file contains 1,000 observations. File names combine one color (`white`, `red`, `green` or `blue`) and one brightness level (`64`, `128` or `255`), as in `white_64.csv`.

| Variable | CSV column | Interpretation | Space |
| --- | --- | --- | --- |
| $A_1,A_2$ | `pol_1`, `pol_2` | Motor settings | $S^1$ |
| $M_1,M_2$ | `angle_1`, `angle_2` | Calibrated angle readings | $S^1$ |
| $V$ | `vis_3` | Transmitted light intensity | $\mathbb{R}$ |

In the reference graph (Figure 3), each $M_i$ has parent $A_i$, and $V$ has both motor settings as parents. Per condition, two edits add the other motor to an angle sensor and four edits remove one true parent. This gives 24 additions and 48 deletions per method.

All three methods use five consecutive outer folds in CSV order. For each response, compare the reference parent set $P_{\ast}$ with the edited set $P_e$.

- **Full REJ** uses $k=10$ and a penalty of $1/\sqrt{1000}$ per parent. The log-Jacobian vanishes on $S^1$ and $\mathbb{R}$ wherever the residual map is defined.
- **KCDC (parent-set adaptation)** ranks the candidate parent sets by the variability of conditional mean embedding norms, as described below.
- **Huang's CV likelihood** represents each angle by the block $(\cos\theta,\sin\theta)$ and light intensity by a scalar. For two parents, it multiplies the parent kernels before centering.

#### KCDC (parent-set adaptation)

Building on the ideas for multivariable extensions in [Section 5 of Mitrovic, Sejdinovic and Teh (2018)](https://proceedings.neurips.cc/paper_files/paper/2018/file/73fed7fd472e502d8908794430511f4d-Paper.pdf#page=8), we extend KCDC to compare candidate parent sets in the light tunnel WPA and CPD tasks. We hold the response $Y$ fixed and vary the parent set $P$.

For each fold $f$, we fit the conditional mean embedding on the training rows and evaluate its norm $q_{fi}(P)$ at each held-out parent value $x_{i,P}$ in the validation fold $V_f$. The [parent-set score](lt_malus_v1/scoring.py) averages the five within-fold variances.

$$
q_{fi}(P)=\left\|\widehat{\mu}^{(-f)}_{Y\mid X_P=x_{i,P}}\right\|_{\mathcal H_Y},\qquad S(P)=\frac{1}{5}\sum_{f=1}^5\operatorname{Var}_{i\in V_f}\!\left(q_{fi}(P)\right).
$$

Each variance uses the divisor $\lvert V_f\rvert$. The method uses an uncentered Gaussian kernel for each node, with width equal to the median positive distance between training observations. Angles use the same two-coordinate representation as in Huang's CV likelihood. A two-parent set uses the product of the two motor kernels.

For the empty parent set, every input has the same unconditional embedding, so $S(\varnothing)=0$. Removing the only parent of an angle sensor therefore yields a score no larger than the reference score. Deleting a parent of the light sensor instead compares two nonempty sets.

#### Running the light tunnel experiment

Run all 12 conditions to obtain the four rows of Table 1, Panel B.

```shell
python -m lt_malus_v1.run_parent_edits
```

The following example saves detailed results for two conditions in a separate directory.

```shell
python -m lt_malus_v1.run_parent_edits --data-dir dataset/lt_malus_v1 --condition white_255 --condition red_64 --workers 2 --details --output-dir outputs/light-subset
```

| Argument | Type | Default | Meaning |
| --- | --- | --- | --- |
| `--data-dir` | Path | `dataset/lt_malus_v1` | Directory containing the condition CSVs. |
| `--output-dir` | Path | `outputs/real_light_tunnel_motor` | Destination for the selected conditions. |
| `--condition` | Choice | All 12 | Use a file stem such as `red_64`. Repeat the option to select multiple conditions. |
| `--workers` | Integer | `12` | Maximum concurrent conditions. Each process uses one numerical thread. |
| `--details` | Flag | Off | Write full tables, diagnostics, `run_config.json` and `edit_gaps.pdf`. Use compact mode for `error_rate.pdf`. |

## Reproducing the figures and Table 1

Run the five full commands above in compact mode (omit `--details`). For sound localization, use `--analysis all`. The paths below are relative to `outputs/` and use the example run IDs. Each directory contains a `summary.csv` with rates expressed as fractions.

| Manuscript result | Output directory | File or field to use |
| --- | --- | --- |
| Figure 1, left · WPA | `syn_wpa_S2_p_8_n_500/wpa/` | `wpa_error_rate_boxplot.pdf` |
| Figure 1, right · CPD | `syn_cpd_S2_p_8_n_500/cpd/` | `cpd_error_rate_boxplot.pdf` |
| Figure 2 · Edge reversal | `syn_rev_S2_p_2_n_500/rev/` | `direction_score_gap.pdf` |
| Table 1, Panel A · Sound localization | `real_sound_localization/` | `error_rate` by `phase` and `method` |
| Table 1, Panel B · Light tunnel | `real_light_tunnel_motor/` | `mean_error_rate` by `task` and `method` |

### Figures 1–3

**Figure 1.** Place the WPA and CPD PDFs side by side. Each panel shows the 100 simulation-level error rates per method. Compare `mean_error_rate` and `median` with the percentages below.

| Method | WPA mean | WPA median | CPD mean | CPD median |
| --- | ---: | ---: | ---: | ---: |
| Full REJ | 0.00% | 0.00% | 3.85% | 0.00% |
| No Jacobian | 0.00% | 0.00% | 3.85% | 0.00% |
| No penalty | 19.46% | 18.47% | 2.16% | 0.00% |
| Entropy Only | 19.46% | 18.47% | 2.16% | 0.00% |

**Figure 2.** The left panel uses known centers and the right panel uses kernel Fréchet regression. For each combination of `scenario_id`, `mechanism` and `method`, multiply `forward_rate` or `reverse_rate` by `n_simulations` to recover the corresponding count.

| Scenario | Direction counted | Known centers, Full REJ | Known centers, No Jacobian | Fitted, Full REJ | Fitted, No Jacobian |
| --- | --- | ---: | ---: | ---: | ---: |
| S1 | $X\to Y$ | 71 | 17 | 70 | 16 |
| S2 | $X\to Y$ | 72 | 96 | 73 | 94 |
| S3 | $Y\to X$ | 57 | 95 | 47 | 98 |

Each count is out of 100. The S3 row reports reverse preferences in the reversible setting. The Full REJ median gaps (`d_median`) in S3 are $-0.0064$ nats with known centers and $0.0024$ nats with fitted mechanisms.

**Figure 3.** The manuscript draws the light tunnel reference graph directly in LaTeX. The [parent sets used by the scoring code](lt_malus_v1/data.py) specify the same four edges.

### Table 1 · Real-data reference error rates (%)

**Panel A. Virtual sound localization.** Use `denominator` for the number of decisions and multiply `error_rate` by 100. The second row gives each listener equal weight.

| Phase | Decisions | Full REJ | KCDC | Huang's CV likelihood |
| --- | ---: | ---: | ---: | ---: |
| Held-out listeners (`primary`) | 24 | 8.33 | 100.00 | 62.50 |
| Successive training blocks (`blocks`) | 52 | 7.41 | 88.89 | 83.33 |

**Panel B. Causal Chambers light tunnel.** Use `n` for the number of comparisons and multiply `mean_error_rate` by 100. The last two rows partition the 48 deletions by response.

| Task | Comparisons | Full REJ | KCDC (parent-set adaptation) | Huang's CV likelihood |
| --- | ---: | ---: | ---: | ---: |
| Wrong parent addition (`WPA`) | 24 | 0.00 | 0.00 | 0.00 |
| Correct parent deletion (`CPD`) | 48 | 0.00 | 100.00 | 4.17 |
| Angle sensors (`CPD_angle`) | 24 | 0.00 | 100.00 | 0.00 |
| Transmitted light intensity (`CPD_light`) | 24 | 0.00 | 100.00 | 8.33 |

Panel B weights the 12 conditions equally. An edit counts as an error if $S(P_e)-S(P_{\ast}) < -\tau$. Ties and unscorable edits remain in the denominator. Alongside `error` and `mean_error_rate`, the compact summary reports `correct`, `tie`, `unscorable`, `mean_correct_rate` and `mean_coverage`. With `--details`, `parent_edits.csv` gives the individual comparisons and `local_fold_scores.csv` records the fold scores, including the `analytic_empty` flag for KCDC (parent-set adaptation).

The compact runs also generate `primary_error_rate.pdf` and `block_error_rate.pdf` for Panel A and `error_rate.pdf` for Panel B. These are additional visualizations of the values in Table 1.

## Reproducibility notes

### Resuming a run

To split a synthetic batch into two parts, keep `--details` on both invocations.

```shell
python -m Ablation_Study.syn_cpd_S2_p_8_n_500 --run-id cpd-split --stop 50 --details --diagnostic-plot
python -m Ablation_Study.syn_cpd_S2_p_8_n_500 --run-id cpd-split --start 51 --resume --details
```

The second command checks the configuration, source files and checkpoints, skips completed simulations and summarizes the full batch. Use a new ID after changing source code, software versions or the backend. **A successful compact run replaces the run directory and removes checkpoints**, including when resuming. Detailed reverse-edge runs write `direction_summary.csv` in place of `summary.csv`.

Use a separate `--output-dir` for each real-data subset or export mode. Reusing a directory can overwrite same-named files or remove earlier reports.

### Random seeds and cross-validation

Supplement S5.3 describes the estimation procedure. Table S5.2 lists the evaluation units, neighbor orders and edge penalties.

- WPA and CPD start at seed `20261117`. The edge reversal task starts at `2026112001`. Each simulation adds its one-based ID minus one to the starting seed.
- Sound localization ranks listeners within each group by a SHA-256 digest of the seed `20261121`, group and listener ID. A second ranking assigns the 12 development listeners to three folds of four. Training blocks use three consecutive folds within the fitting block. Detailed primary results include stratified bootstrap intervals based on 10,000 resamples of the held-out listeners.
- For REJ kernel regression, three-fold validation on the training sample compares bandwidth multipliers $1/8, 1/4, 1/2, 1, 2, 4$. Among multipliers whose mean squared prediction errors lie within $10^{-12}$ of the minimum, the code selects the largest.

## References

- Hein (2009). [Robust Nonparametric Regression with Metric-Space Valued Output](https://papers.nips.cc/paper_files/paper/2009/hash/92977ae4d2ba21425a59afb269c2a14e-Abstract.html).
- Kozachenko and Leonenko (1987). [Sample Estimate of the Entropy of a Random Vector](https://www.mathnet.ru/php/archive.phtml?jrnid=ppi&option_lang=eng&paperid=797&wshow=paper). For the formula using the $k$-th nearest neighbor, see [Kraskov, Stögbauer and Grassberger (2004), Eq. 20](https://doi.org/10.1103/PhysRevE.69.066138).
- Miolane et al. (2020). [Geomstats: A Python Package for Riemannian Geometry in Machine Learning](https://www.jmlr.org/papers/v21/19-027.html).
- Mitrovic, Sejdinovic and Teh (2018). [Causal Inference via Kernel Deviance Measures](https://proceedings.neurips.cc/paper_files/paper/2018/hash/73fed7fd472e502d8908794430511f4d-Abstract.html).
- Huang et al. (2018). [Generalized Score Functions for Causal Discovery](https://pmc.ncbi.nlm.nih.gov/articles/PMC6123020/).
- Steadman et al. (2019). [Short-term effects of sound localization training in virtual reality](https://doi.org/10.1038/s41598-019-54811-w).
- Gamella, Peters and Bühlmann (2025). [Causal chambers as a real-world physical testbed for AI methodology](https://www.nature.com/articles/s42256-024-00964-x).

## Citation

Citation details will be added later.

## License

The code in this repository is licensed under the [MIT License](LICENSE).

The [sound localization archive](https://zenodo.org/records/2594832) and the [Causal Chambers dataset](https://github.com/juangamella/causal-chamber/tree/main/datasets/lt_malus_v1) are distributed separately under their respective licenses.
