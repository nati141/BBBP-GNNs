import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.base import BaseEstimator, TransformerMixin


class MoleculeCleaner(BaseEstimator, TransformerMixin):
    """
    Clean raw SMILES before graph generation.

    This transformer can handle:
    - a single SMILES string
    - a list of SMILES strings
    - a pandas Series of SMILES
    - a pandas DataFrame containing SMILES and optionally labels

    Main steps:
    1. Convert raw SMILES into sanitized RDKit molecules.
    2. Remove invalid molecules.
    3. Keep the largest molecular fragment to remove salts/solvents.
    4. Neutralize molecules where possible.
    5. Convert to canonical SMILES.
    6. Recreate a sanitized RDKit molecule from the cleaned SMILES.
    7. If labels are available, remove cleaned molecules with conflicting labels.
    8. Deduplicate cleaned molecules.

    Attributes after transform / fit_transform:
    - cleaning_report_: summary counts
    - failed_rows_: molecules that failed cleaning
    - conflicting_rows_: cleaned duplicate molecules with conflicting labels
    """

    def __init__(self, smiles_col="smiles", label_col="p_np"):
        self.smiles_col = smiles_col
        self.label_col = label_col

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = self._to_dataframe(X)

        has_labels = self.label_col in df.columns

        largest_fragment_chooser = rdMolStandardize.LargestFragmentChooser()
        uncharger = rdMolStandardize.Uncharger()

        cleaned_rows = []
        failed_rows = []

        for _, row in df.iterrows():
            raw_smiles = row[self.smiles_col]
            label = row[self.label_col] if has_labels else None

            mol = self._mol_from_smiles(raw_smiles)

            if mol is None:
                failed_rows.append({
                    "original_smiles": raw_smiles,
                    "reason": "invalid_rdkit_molecule",
                })
                continue

            try:
                # Keep the largest fragment to remove salts, solvents, and counterions.
                mol = largest_fragment_chooser.choose(mol)

                # Neutralize where possible.
                mol = uncharger.uncharge(mol)

                # Store a canonical version of the cleaned molecule.
                clean_smiles = Chem.MolToSmiles(mol, canonical=True)

                # Recreate the molecule to make sure the final cleaned SMILES is valid.
                clean_mol = self._mol_from_smiles(clean_smiles)

            except Exception as error:
                failed_rows.append({
                    "original_smiles": raw_smiles,
                    "reason": "standardization_failed",
                    "error": str(error),
                })
                continue

            if clean_mol is None:
                failed_rows.append({
                    "original_smiles": raw_smiles,
                    "clean_smiles": clean_smiles,
                    "reason": "cleaned_smiles_invalid",
                })
                continue

            cleaned_row = {
                "original_smiles": raw_smiles,
                "clean_smiles": clean_smiles,
                "mol": clean_mol,
            }

            if has_labels:
                cleaned_row[self.label_col] = label

            cleaned_rows.append(cleaned_row)

        cleaned_df = pd.DataFrame(cleaned_rows)

        if cleaned_df.empty:
            df_clean = cleaned_df
            conflicting_rows = pd.DataFrame()
            n_duplicate_rows_removed = 0
            n_conflicting_molecules = 0
            n_conflicting_rows_removed = 0

        elif has_labels:
            df_clean, duplicate_report = self._remove_bad_duplicates_with_labels(
                cleaned_df
            )

            conflicting_rows = duplicate_report["conflicting_rows"]
            n_duplicate_rows_removed = duplicate_report["n_duplicate_rows_removed"]
            n_conflicting_molecules = duplicate_report["n_conflicting_molecules"]
            n_conflicting_rows_removed = duplicate_report["n_conflicting_rows_removed"]

        else:
            n_before_dedup = len(cleaned_df)

            df_clean = cleaned_df.drop_duplicates(
                subset=["clean_smiles"],
                keep="first",
            ).reset_index(drop=True)

            conflicting_rows = pd.DataFrame()
            n_duplicate_rows_removed = n_before_dedup - len(df_clean)
            n_conflicting_molecules = 0
            n_conflicting_rows_removed = 0

        self.failed_rows_ = pd.DataFrame(failed_rows)
        self.conflicting_rows_ = conflicting_rows

        self.cleaning_report_ = {
            "n_input_rows": len(df),
            "n_failed_rows": len(failed_rows),
            "n_valid_after_cleaning": len(cleaned_df),
            "n_duplicate_rows_removed": n_duplicate_rows_removed,
            "n_conflicting_molecules": n_conflicting_molecules,
            "n_conflicting_rows_removed": n_conflicting_rows_removed,
            "n_final_rows": len(df_clean),
        }

        return df_clean

    def _to_dataframe(self, X):
        """
        Convert supported input formats into a dataframe with a SMILES column.
        """
        if isinstance(X, str):
            return pd.DataFrame({self.smiles_col: [X]})

        if isinstance(X, pd.Series):
            return pd.DataFrame({self.smiles_col: X})

        if isinstance(X, list):
            return pd.DataFrame({self.smiles_col: X})

        if isinstance(X, pd.DataFrame):
            return X.copy()

        raise TypeError(
            "Input must be a SMILES string, list, pandas Series, or pandas DataFrame."
        )

    def _mol_from_smiles(self, smiles):
        """
        Convert a SMILES string into a sanitized RDKit molecule.

        Returns None if RDKit cannot create a valid molecule.
        """
        if pd.isna(smiles):
            return None

        try:
            return Chem.MolFromSmiles(str(smiles), sanitize=True)
        except Exception:
            return None

    def _remove_bad_duplicates_with_labels(self, cleaned_df):
        """
        Resolve duplicate molecules after cleaning.

        Rules:
        - Same clean_smiles + same label: keep one row.
        - Same clean_smiles + conflicting labels: remove all rows for that molecule.
        """
        label_counts = cleaned_df.groupby("clean_smiles")[self.label_col].nunique(
            dropna=False
        )

        conflicting_smiles = label_counts[label_counts > 1].index
        conflict_mask = cleaned_df["clean_smiles"].isin(conflicting_smiles)

        conflicting_rows = cleaned_df.loc[
            conflict_mask,
            ["clean_smiles", self.label_col, "original_smiles"],
        ].copy()

        conflicting_rows = conflicting_rows.sort_values(
            by=["clean_smiles", self.label_col, "original_smiles"]
        ).reset_index(drop=True)

        non_conflicting_df = cleaned_df.loc[~conflict_mask].copy()

        n_before_dedup = len(non_conflicting_df)

        df_clean = non_conflicting_df.drop_duplicates(
            subset=["clean_smiles"],
            keep="first",
        ).reset_index(drop=True)

        report = {
            "n_duplicate_rows_removed": n_before_dedup - len(df_clean),
            "n_conflicting_molecules": len(conflicting_smiles),
            "n_conflicting_rows_removed": len(conflicting_rows),
            "conflicting_rows": conflicting_rows,
        }

        return df_clean, report