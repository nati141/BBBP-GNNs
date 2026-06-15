import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors


# Feature encoding notes:
# The lists below define the allowed categories for one-hot encoding.
# If a molecule contains a value outside one of these lists, it is encoded
# in the final "other" position for that feature group.
#
# The real work happens in atom_features(), bond_features(), and global_features().
# The constants here only make sure every atom/bond gets a fixed-length vector.

ATOM_TYPES = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53]
ATOM_TYPE_NAMES = ["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"]

ATOM_DEGREES = [0, 1, 2, 3, 4, 5]
ATOM_TOTAL_HS = [0, 1, 2, 3, 4]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]

HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
HYBRIDIZATION_NAMES = ["SP", "SP2", "SP3", "SP3D", "SP3D2"]

CHIRAL_TAGS = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
]
CHIRAL_TAG_NAMES = ["unspecified", "tetrahedral_cw", "tetrahedral_ccw"]

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_TYPE_NAMES = ["single", "double", "triple", "aromatic"]

BOND_STEREO = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
]
BOND_STEREO_NAMES = ["none", "any", "z", "e", "cis", "trans"]


def one_hot_with_unknown(value, choices):
    """
    One-hot encode a categorical value.

    The output length is len(choices) + 1.
    The extra final position is used when value is not in choices.
    """
    encoding = [float(value == choice) for choice in choices]
    encoding.append(float(value not in choices))
    return encoding


def atom_features(atom):
    """
    Convert an RDKit atom into a fixed-length numeric feature vector.

    Categorical/discrete atom properties are one-hot encoded.
    Binary and continuous properties are appended directly.

    Atom-level features go into PyG data.x.
    """
    categorical_features = [
        (atom.GetAtomicNum(), ATOM_TYPES),
        (atom.GetDegree(), ATOM_DEGREES),
        (atom.GetFormalCharge(), FORMAL_CHARGES),
        (atom.GetTotalNumHs(), ATOM_TOTAL_HS),
        (atom.GetHybridization(), HYBRIDIZATIONS),
        (atom.GetChiralTag(), CHIRAL_TAGS),
    ]

    numeric_features = [
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        float(atom.GetMass()) * 0.01,
    ]

    features = []

    for value, choices in categorical_features:
        features += one_hot_with_unknown(value, choices)

    features += numeric_features

    return np.asarray(features, dtype=np.float32)


def bond_features(bond):
    """
    Convert an RDKit bond into a fixed-length numeric feature vector.

    Categorical/discrete bond properties are one-hot encoded.
    Binary properties are appended directly.

    Bond-level features go into PyG data.edge_attr.
    This function expects a real RDKit bond, not bond=None.
    """
    categorical_features = [
        (bond.GetBondType(), BOND_TYPES),
        (bond.GetStereo(), BOND_STEREO),
    ]

    numeric_features = [
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
    ]

    features = []

    for value, choices in categorical_features:
        features += one_hot_with_unknown(value, choices)

    features += numeric_features

    return np.asarray(features, dtype=np.float32)


def global_features(mol):
    """
    Compute molecule-level descriptors.

    These features go into data.global_x, not data.x.
    They should be standardized later using training-set statistics only.
    """
    formal_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())

    features = [
        Descriptors.MolWt(mol),
        rdMolDescriptors.CalcTPSA(mol),
        Crippen.MolLogP(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol),
        mol.GetNumHeavyAtoms(),
        rdMolDescriptors.CalcNumRings(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol),
        rdMolDescriptors.CalcFractionCSP3(mol),
        formal_charge,
    ]

    return np.asarray(features, dtype=np.float32)


# The functions below are only for later explainability/debugging.
# They are not used by the model. They let us map vector positions back to
# human-readable feature names if we want to inspect feature importance,
# debug shapes, or explain what data.x / edge_attr / global_x contain.

def atom_feature_names():
    names = []

    categorical_names = [
        [f"atom_{name}" for name in ATOM_TYPE_NAMES] + ["atom_other"],
        [f"degree_{degree}" for degree in ATOM_DEGREES] + ["degree_other"],
        [f"formal_charge_{charge}" for charge in FORMAL_CHARGES] + ["formal_charge_other"],
        [f"total_hs_{num_h}" for num_h in ATOM_TOTAL_HS] + ["total_hs_other"],
        [f"hybridization_{name}" for name in HYBRIDIZATION_NAMES] + ["hybridization_other"],
        [f"chiral_{name}" for name in CHIRAL_TAG_NAMES] + ["chiral_other"],
    ]

    for group in categorical_names:
        names += group

    names += [
        "is_aromatic",
        "is_in_ring",
        "atomic_mass_scaled",
    ]

    return names


def bond_feature_names():
    names = []

    categorical_names = [
        [f"bond_{name}" for name in BOND_TYPE_NAMES] + ["bond_other"],
        [f"stereo_{name}" for name in BOND_STEREO_NAMES] + ["stereo_other"],
    ]

    for group in categorical_names:
        names += group

    names += [
        "is_conjugated",
        "is_in_ring",
    ]

    return names


def global_feature_names():
    return [
        "mol_weight",
        "tpsa",
        "logp",
        "hbd",
        "hba",
        "rotatable_bonds",
        "heavy_atom_count",
        "ring_count",
        "aromatic_ring_count",
        "fraction_csp3",
        "formal_charge",
    ]