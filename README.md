
# Learning Time-Series Shapelets

**Interpretable Time-Series Classification, Representation Learning and Optimization**

MVA Master's — Machine Learning for Time Series, 2025–2026

**Authors:** Jules Royer and Tristan Montalbetti

[Scientific Report](report/report.pdf) · [Research Notebook](learning_shapelets_research.ipynb)

## 1. Project Overview

Shapelets are discriminative temporal subsequences that enable time-series classification through the detection of meaningful local patterns.

This project builds upon the following research paper:

> Grabocka, J., Schilling, N., Wistuba, M., and Schmidt-Thieme, L. (2014).
> **[Learning Time-Series Shapelets](https://doi.org/10.1145/2623330.2623613)**.
> Proceedings of the 20th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.

The paper formulates shapelet discovery as a supervised optimization problem, jointly learning temporal patterns and a classifier through gradient-based optimization.

Our project investigates the interpretability, representational capacity and optimization dynamics of learned shapelets through theoretical analysis, experimental reproduction using `tslearn`, and a custom PyTorch implementation.



## 2. Scientific Contributions

- **Mathematical foundations:** study of Learning Time-Series Shapelets, differentiable distance approximations and supervised temporal representation learning.
- **Representation learning and interpretability:** investigation of learned temporal motifs, model capacity, discriminative power and robustness to temporal perturbations.
- **Custom PyTorch implementation:** vectorized distance computations, multiscale shapelets, initialization strategies and selective regularization.
- **Experimental investigation:** comparison with nearest-neighbor baselines, optimization sensitivity analysis and multiclass classification on GunPoint and ElectricDevices.

<p align="center">
  <img src="report/figures/results_shapelets_ucr_viz_k_frac_-1_l_0_2_lr_0_01_max_iter_5000_r_3_reg_0_01_seed_0_GunPoint_top_shapelets.png" width="80%">
</p>

<p align="center">
  <img src="report/figures/electric_shaplets.png" width="80%">
</p>

<p align="center">
  <em>Learned discriminative shapelets on GunPoint (top) and ElectricDevices (bottom).</em>
</p>

For the mathematical derivations, experimental protocols and detailed scientific analysis, see the [full scientific report](report/report.pdf).


## 3. Main Findings

### Classification Performance

| Model | GunPoint | ElectricDevices |
|---|---:|---:|
| 1-NN Euclidean | ~90% | 45% |
| 1-NN DTW | ~90% | 61% |
| tslearn LTS — 2 shapelets | 95.33% | — |
| tslearn LTS — 66 shapelets | 98.00% | — |
| tslearn LTS — 9 shapelets | 99.33% | — |
| Custom PyTorch LTS | 98.00% | 68% |

### Scientific Insights

- **Compact representations:** nine learned shapelets outperform the original 66-shapelet configuration on GunPoint, suggesting substantial redundancy in larger models.
- **Locality–expressiveness trade-off:** excessively short shapelets may lack discriminative structure, while longer shapelets can be too restrictive.
- **Interpretability:** the most discriminative temporal motifs do not necessarily correspond to the most intuitive human explanations.
- **Optimization:** data-driven initialization and selective weight decay help preserve meaningful temporal structures and improve convergence.
- **Computational efficiency:** the custom PyTorch implementation achieved approximately 30× faster training in one reported GunPoint comparison.
- **Robustness:** learned shapelets remain sensitive to temporal shifts and noise, with robustness comparable to nearest-neighbor baselines in our experiments.

These results are specific to the investigated datasets and experimental configurations. Some hyperparameter searches use test-set accuracy for model selection, so the best reported scores should be interpreted as exploratory results rather than independent estimates of generalization performance.

## 4. Repository Structure

| Path | Description |
|---|---|
| `learning_shapelets_research.ipynb` | Main research notebook containing implementations, experiments and visualizations |
| `requirements.txt` | Python dependencies |
| `report/report.pdf` | Complete scientific report |
| `report/report.tex` | LaTeX source of the report |
| `report/figures/` | Scientific figures and supplementary experimental visualizations |

## 5. Installation and Usage

Create a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Launch the research notebook:

```bash
jupyter notebook learning_shapelets_research.ipynb
```

The notebook contains the scientific implementations, experimental configurations and saved results.

The datasets are accessed through the UCR Time Series Classification Archive using `tslearn`.

## 6. Scientific Report

The complete [scientific report](report/report.pdf) contains:

- Mathematical formulation of Learning Time-Series Shapelets.
- Shapelet transform and differentiable soft-minimum approximation.
- Multiscale shapelet configurations.
- Custom PyTorch architecture and optimization strategies.
- Experimental protocols, quantitative results and ablation studies.
- Detailed interpretability and robustness analyses.

The report can be compiled from its LaTeX sources:

```bash
cd report
latexmk -pdf report.tex
```


## 7. Additional Resources

- [tslearn](https://tslearn.readthedocs.io/) — Machine learning library for time-series analysis, including the reference shapelet implementation used in our experiments.
- [UCR Time Series Classification Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/) — Benchmark datasets for time-series classification, including GunPoint and ElectricDevices.
- [PyTorch](https://pytorch.org/) — Deep learning framework used for our custom shapelet implementation.

