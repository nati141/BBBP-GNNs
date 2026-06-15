# BBBP Graph Neural Network Benchmark

This project is a hands-on graph neural network study for molecular property prediction. The BBBP blood-brain barrier penetration benchmark from MoleculeNet was used as a practical challenge: build a full pipeline for SMILES cleaning, molecular graph featurization, GNN training, model selection, and scaffold-based evaluation.

The project started as a learning exercise, but the final result is a reasonably serious benchmark run. Random splits are used as a development step for comparing model families and selecting candidate configurations. Scaffold splits are used as the main evaluation setting because MoleculeNet recommends scaffold-based evaluation for molecular generalization.

## Dataset

`BBBP.csv` is the Blood-Brain Barrier Penetration dataset from MoleculeNet. MoleculeNet lists BBBP as a binary physiology classification task with scaffold splitting and ROC-AUC as the relevant benchmark setting. The MoleculeNet website reports comparatively low held-out test ROC-AUC values for its original BBBP model set, which made this dataset a useful challenge for testing whether a modern PyTorch Geometric GNN pipeline could do better.

Reference:

Wu, Z., Ramsundar, B., Feinberg, E. N., Gomes, J., Geniesse, C., Pappu, A. S., Leswing, K., & Pande, V. (2018). [MoleculeNet: A Benchmark for Molecular Machine Learning](https://arxiv.org/abs/1703.00564). *Chemical Science*, 9, 513-530.

## Project Structure

```text
.
|-- BBBP.csv
|-- random_trials.ipynb
|-- scaffold_trials.ipynb
|-- requirements.txt
|-- results/
|   |-- random_split/
|   |   |-- model_search_results.csv
|   |   |-- best_model_test_metrics.csv
|   |   `-- models/
|   `-- scaffold_split/
|       |-- model_search_results.csv
|       |-- best_model_test_metrics.csv
|       `-- models/
`-- utils/
    |-- cleaning.py
    |-- features.py
    |-- graph.py
    |-- pipeline.py
    |-- models.py
    `-- experiment.py
```

## Method

The molecule pipeline has four stages:

1. Clean raw SMILES with `MoleculeCleaner`.
2. Convert cleaned RDKit molecules into PyTorch Geometric graphs with `GraphFeaturizationPipeline`.
3. Train several graph neural network families from `utils.models`.
4. Evaluate random and scaffold splits with shared training logic from `utils.experiment`.

The graph representation includes:

- atom-level categorical and numeric features,
- bond-level features,
- graph-level molecular descriptors such as molecular weight, TPSA, logP, H-bond counts, ring counts, fraction CSP3, and formal charge.

The model families tested are:

- `GraphConv`
- `GINE`
- `NNConv`
- `AttentiveFP`

## Results

### Random Split

The random split was used as the development sandbox. It gives quick feedback on whether the graph featurization and model families are learning useful signal, but it is not treated as the main benchmark because structurally similar molecules can appear across train, validation, and test sets.

Best random-split validation result:

| Model | Validation ROC-AUC | Validation Accuracy | Validation F1 |
|---|---:|---:|---:|
| AttentiveFP | 0.9743 | 0.9077 | 0.9412 |

Best random-split test result:

| Model | Test ROC-AUC | Test Accuracy | Test Balanced Accuracy | Test F1 |
|---|---:|---:|---:|---:|
| AttentiveFP | 0.9471 | 0.9184 | 0.8713 | 0.9474 |

The random split shows that the pipeline is learning the task: several graph model families reach high validation ROC-AUC, and even simpler models such as `GraphConv` perform competitively.

### Scaffold Split

The scaffold split is the main benchmark setting. Molecules are grouped by Murcko scaffold, so validation and test sets contain scaffold groups held out from training. This better reflects the drug-discovery use case where a model must generalize to new chemical series.

For the scaffold experiment, the best random-split config from each model family was selected and rerun under scaffold splitting.

Best scaffold-split validation result:

| Model | Validation ROC-AUC | Validation Accuracy | Validation F1 |
|---|---:|---:|---:|
| GINE | 0.9146 | 0.8274 | 0.8896 |

Best scaffold-split test result:

| Model | Test ROC-AUC | Test Accuracy | Test Balanced Accuracy | Test F1 |
|---|---:|---:|---:|---:|
| GINE | 0.8774 | 0.8359 | 0.7198 | 0.8974 |

The drop from random-split test ROC-AUC `0.9471` to scaffold-split test ROC-AUC `0.8774` is expected. The random split helped guide model development, while the scaffold split gives the more meaningful read on generalization.

## Benchmark Context

The main comparison target is MoleculeNet itself, because this project was built around the BBBP benchmark as presented there. MoleculeNet introduced BBBP as part of a broader benchmark suite and reports ROC-AUC values for several classical and neural baselines on the MoleculeNet website.

This project's scaffold-split test ROC-AUC is `0.8774`, using only 2D molecular graphs and RDKit-derived descriptors. That is a strong result relative to the original MoleculeNet BBBP website chart, but it should still be read with care: exact numbers depend on preprocessing choices, split construction, random seeds, and implementation details.

Other papers have since reported BBBP results with different modeling assumptions, including hyperdimensional computing, drug-protein relational graphs, and 3D geometric message passing. Those works are useful context, but they are not treated here as direct baselines because the inputs and evaluation protocols are not always identical.

Reference:

- Wu et al., [MoleculeNet: A Benchmark for Molecular Machine Learning](https://arxiv.org/abs/1703.00564)

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebooks in order:

1. `random_trials.ipynb`
2. `scaffold_trials.ipynb`

The scaffold notebook expects `results/random_split/model_search_results.csv` to exist, because it selects the best random-split config from each model family before rerunning those configs under scaffold splitting.

## Notes

- The saved `.pt` files in `results/**/models/` contain model state dictionaries plus config metadata.
- Training histories are kept in memory during notebook execution but are not saved as separate CSV files.
- `utils/__pycache__/` and notebook checkpoint files are ignored for GitHub cleanliness.
