# GNN vs Classical ML — Molecular Solubility Prediction

Benchmarking Graph Neural Networks against classical machine learning
for predicting aqueous solubility from molecular structure.

## Overview

This project answers a direct question: **does treating a molecule as a graph
improve solubility prediction over hand-crafted molecular descriptors?**

The same ESOL dataset (1,128 molecules, Delaney 2004) is used across all
models, enabling a clean apples-to-apples comparison. Classical ML models
(from [my previous project](https://github.com/AISHDM/molecular-solubility-predictor))
used four hand-crafted RDKit features. The GNN here learns directly from
raw atomic graph structure — no manual feature engineering.

## Results

| Model | Test RMSE | Test R² | Test MAE | Features |
|---|---|---|---|---|
| Linear Regression | 1.113 | 0.738 | 0.812 | 4 hand-crafted |
| Random Forest | 0.833 | 0.853 | 0.711 | 4 hand-crafted |
| **GNN (this work)** | **0.860** | **0.824** | **0.641** | raw graph |

![Model Comparison](results/model_comparison.png)

**Key finding:** A simple 3-layer GCN trained on raw molecular graphs
achieves R² = 0.824 — beating Linear Regression by 11.6% but narrowly
trailing Random Forest (R² = 0.853). On this small dataset (~1k molecules),
RF's hand-crafted chemistry features (LogP dominates at 83% importance)
give it an edge over a GNN learning from scratch.

## Architecture

```
Molecule (SMILES)
     ↓
Graph: atoms = nodes (9 features), bonds = edges (3 features)
     ↓
GCNConv(9 → 64) + ReLU       ← atoms gather info from neighbors
GCNConv(64 → 64) + ReLU      ← second round of message passing
GCNConv(64 → 64) + ReLU      ← third round
     ↓
Global Mean Pooling           ← all atoms → one molecule vector
     ↓
Linear(64→32) + ReLU + Dropout(0.1)
Linear(32→1)                  ← predicted log solubility
```

Trained for 200 epochs with Adam (lr=0.001) and ReduceLROnPlateau
scheduler. Device: Apple MPS (M-series GPU).

## Discussion

The GNN's competitive performance despite having no domain knowledge
is notable. It learned molecular representations purely from graph
structure, while RF was given LogP — the single most predictive
descriptor in classical cheminformatics (83% feature importance in
the previous project).

The train/val loss curves show stable convergence without overfitting,
unlike RF which had a large train/test gap (R² 0.981 vs 0.853).

**Why RF still wins on this dataset:**
- 1,128 molecules is small — GNNs are data-hungry
- LogP encodes decades of chemistry knowledge not in raw atom features
- Simple GCN does not use 3D coordinates or edge features

**What would close the gap:**
- More data (QM9: 130k molecules)
- Edge features in message passing (NNConv/MPNN)
- Pre-trained molecular transformers (ChemBERTa, MolBERT)

## Dataset

ESOL (Estimated SOLubility) — 1,128 organic molecules with
experimentally measured aqueous solubility (log mol/L).
Loaded via `torch_geometric.datasets.MoleculeNet`.

Source: Delaney, J. S. (2004). *J. Chem. Inf. Comput. Sci.*, 44(3), 1000–1005.

## Setup

```bash
git clone https://github.com/AISHDM/gnn-molecular-properties.git
cd gnn-molecular-properties

conda create -n ml-chem python=3.12
conda activate ml-chem

conda install pytorch -c pytorch -y
pip install torch_geometric "numpy<2.0"
pip install -r requirements.txt
```

## Usage

Open `notebooks/01_qm9_exploration.ipynb` and run all cells.

## Project Structure

```
.
├── notebooks/
│   └── 01_qm9_exploration.ipynb   # Full analysis
├── src/
│   └── model.py                    # GNN architecture
├── results/
│   ├── model_comparison.png        # Key result figure
│   └── training_curve.png          # Loss curves
├── requirements.txt
└── README.md
```

## Related

This is the second project in a series benchmarking ML approaches
for molecular property prediction:

1. [Classical ML (LR + RF)](https://github.com/AISHDM/molecular-solubility-predictor) — hand-crafted features
2. **GNN (this repo)** — learned graph representations

## Author

Dheeraj Meena — 2nd year B.Tech, Chemical Engineering, IIT Delhi
