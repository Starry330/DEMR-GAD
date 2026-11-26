# DEMR-GAD: Diffusion-Enhanced Multi-Scale Reconstruction for Graph Anomaly Detection

DEMR-GAD is an **unsupervised node-level graph anomaly detection** framework that integrates feature-guided diffusion enhancement into a multi-scale reconstruction backbone. Building upon GADMR, it aims to alleviate anomaly overfitting and improve the separability of normal and anomalous nodes.

## Framework

<p align="center">
  <img src="assets/framework.png" alt="Overview of the DEMR-GAD framework" width="100%">
</p>

DEMR-GAD consists of two main components:

- **Multi-Scale Reconstruction Backbone:** Captures node–subgraph mutual consistency and multi-layer representation discrepancies through a graph encoder–decoder.
- **Feature-Guided Diffusion Enhancement:** Refines reconstructed node-side and subgraph-side latent representations using dual-branch denoising and discriminative guidance sampling.

The diffusion-enhanced representations are compared with their corresponding encoded cross-scale representations to compute node-level anomaly scores.

## Experimental Results

**ROC-AUC (%)** on six benchmark datasets. The table reports mean results over **10 independent runs** for selected baselines; higher is better.

| Method | Cora | Pubmed | Citeseer | ACM | Books | Reddit | Avg. |
|:--|--:|--:|--:|--:|--:|--:|--:|
| DOMINANT | 85.50 | 80.87 | 92.11 | 80.25 | 41.00 | 55.99 | 72.62 |
| CoLA | 90.71 | 92.97 | 91.45 | 77.42 | 45.14 | 53.34 | 75.17 |
| DiffGAD | 77.07 | 78.43 | 81.02 | 72.94 | 56.26 | 55.84 | 70.26 |
| GADMR | 94.75 | 95.57 | 94.31 | 89.13 | 54.91 | 53.48 | 80.36 |
| **DEMR-GAD (Ours)** | **97.28** | **98.87** | **97.82** | **94.35** | **59.01** | **59.04** | **84.40** |

Compared with the GADMR backbone, **DEMR-GAD improves average ROC-AUC by 4.04 percentage points** across the six datasets.

## Environment

The experiments are conducted on CUDA 11.6 and torch 1.12.0.
Main dependencies:

- torch
- torchvision
- torchaudio
- DGL
- networkx
- NumPy
- SciPy
- scikit-learn
One possible installation is:
```bash
conda create -n DEMR-GAD python=3.7 -y
conda activate DEMR-GAD

# Install the PyTorch build compatible with your CUDA version first.
pip install torch torchvision torchaudio
pip install dgl networkx numpy scipy scikit-learn
```

## How to use

You can modify the parameter settings in diffusion_main.py, then run it directly.

```bash
python diffusion_main.py
```
