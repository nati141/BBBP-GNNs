import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from .graph import graph_from_molecule


class GraphFeaturizationPipeline(BaseEstimator, TransformerMixin):
    """
    Convert cleaned RDKit molecules into PyG graph objects.

    Input should already be cleaned. This pipeline does not clean SMILES.

    Use:
        train_graphs = pipeline.fit_transform(X_train)
        valid_graphs = pipeline.transform(X_valid)
        test_graphs = pipeline.transform(X_test)

    fit_transform() builds training graphs once, fits the scaler on their raw
    graph-level descriptors, scales them, and returns them.

    transform() builds graphs once and scales their graph-level descriptors
    using the scaler fitted on the training set.
    """

    def __init__(self, mol_col="mol", smiles_col="clean_smiles", label_col="p_np"):
        self.mol_col = mol_col
        self.smiles_col = smiles_col
        self.label_col = label_col

    def fit(self, X, y=None):
        """
        Kept only for sklearn compatibility.

        In this project, prefer fit_transform(X_train), because fit() would need
        to build graphs only to fit the scaler and then transform() would build
        them again.
        """
        graphs = self._build_graphs(X)

        self.scaler_ = StandardScaler()
        self.scaler_.fit(self._global_x_matrix(graphs))

        return self

    def fit_transform(self, X, y=None, **fit_params):
        """
        Build training graphs once, fit the scaler, scale global_x, and return graphs.
        """
        graphs = self._build_graphs(X)

        self.scaler_ = StandardScaler()
        self.scaler_.fit(self._global_x_matrix(graphs))

        graphs = self._scale_global_x(graphs)

        self.transform_report_ = {
            "n_input_rows": len(X),
            "n_graphs_created": len(graphs),
            "n_failed_rows": len(self.failed_rows_),
        }

        return graphs

    def transform(self, X):
        """
        Build graphs and scale global_x using the scaler fitted on training data.
        """
        graphs = self._build_graphs(X)
        graphs = self._scale_global_x(graphs)

        self.transform_report_ = {
            "n_input_rows": len(X),
            "n_graphs_created": len(graphs),
            "n_failed_rows": len(self.failed_rows_),
        }

        return graphs

    def _build_graphs(self, X):
        graphs = []
        failed_rows = []

        for row_index, row in X.iterrows():
            try:
                mol = row[self.mol_col]
                label = row[self.label_col] if self.label_col in X.columns else None
                smiles = row[self.smiles_col] if self.smiles_col in X.columns else None

                graph = graph_from_molecule(
                    mol=mol,
                    y=label,
                    smiles=smiles,
                )

                graphs.append(graph)

            except Exception as error:
                failed_rows.append({
                    "row_index": row_index,
                    "smiles": row[self.smiles_col] if self.smiles_col in X.columns else None,
                    "reason": str(error),
                })

        self.failed_rows_ = pd.DataFrame(failed_rows)

        return graphs

    def _global_x_matrix(self, graphs):
        return np.vstack([
            graph.global_x.detach().cpu().numpy()
            for graph in graphs
        ])

    def _scale_global_x(self, graphs):
        global_x_matrix = self._global_x_matrix(graphs)
        scaled_global_x = self.scaler_.transform(global_x_matrix)

        for graph, scaled_features in zip(graphs, scaled_global_x):
            graph.global_x = graph.global_x.new_tensor(scaled_features).view(1, -1)

        return graphs