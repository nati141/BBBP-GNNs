import numpy as np
import torch
from torch_geometric.data import Data

from .features import atom_features, bond_features, global_features


def graph_from_molecule(mol, y=None, smiles=None):
    """
    Convert one cleaned RDKit molecule into one PyTorch Geometric graph.

    The input molecule is expected to already be cleaned before this step.

    The graph contains:
    - data.x: atom-level features
    - data.edge_index: bidirectional chemical bonds
    - data.edge_attr: bond-level features
    - data.global_x: raw molecule-level descriptors
    - data.y: optional label
    - data.smiles: optional cleaned SMILES

    Self-loops are not added here.
    """
    if mol is None:
        raise ValueError("mol cannot be None.")

    if mol.GetNumAtoms() == 0:
        raise ValueError("mol has no atoms.")

    atom_feature_list = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(np.vstack(atom_feature_list), dtype=torch.float)

    edge_indices = []
    edge_attrs = []

    for bond in mol.GetBonds():
        start = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        bond_feature = bond_features(bond)

        edge_indices.append([start, end])
        edge_indices.append([end, start])

        edge_attrs.append(bond_feature)
        edge_attrs.append(bond_feature)

    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(np.vstack(edge_attrs), dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 0), dtype=torch.float)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        global_x=torch.tensor(global_features(mol), dtype=torch.float).view(1, -1),
    )

    if y is not None:
        data.y = torch.tensor([y], dtype=torch.long)

    if smiles is not None:
        data.smiles = smiles

    return data