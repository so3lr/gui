"""Build a single, reproducible starting geometry from a user-supplied SMILES string."""

import hashlib

import numpy as np
from ase.formula import Formula
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

MAX_ATOMS = 256
SEED = 20261119


def _separate_fragments(coords, parts):
    shifted = np.array(coords, dtype=float, copy=True)
    offset = 0.0
    for part in parts:
        indices = list(part)
        shifted[indices, 0] += offset - float(shifted[indices, 0].min())
        offset = float(shifted[indices, 0].max()) + 3.5
    return shifted


def from_smiles(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Enter a SMILES string, for example CCO for ethanol.")
    smiles = smiles.strip()
    if len(smiles) > 4096 or any(c.isspace() for c in smiles):
        raise ValueError("Enter one SMILES string of up to 4096 characters, without a name or spaces.")

    parser = Chem.SmilesParserParams()
    parser.parseName = False
    parser.allowCXSMILES = False
    molecule = Chem.MolFromSmiles(smiles, parser)
    if molecule is None:
        raise ValueError("RDKit could not read this SMILES. Check the rings, bonds and brackets.")
    if any(not 1 <= atom.GetAtomicNum() <= 85 for atom in molecule.GetAtoms()):
        raise ValueError("Use elements from hydrogen to astatine. Replace any wildcard atoms.")
    if any(atom.GetIsotope() for atom in molecule.GetAtoms()):
        raise ValueError("Isotope-specific masses are unavailable in this workbench. Use an unlabeled structure.")

    canonical = Chem.MolToSmiles(molecule, isomericSmiles=True)
    charge = Chem.GetFormalCharge(molecule)
    if abs(charge) > 10:
        raise ValueError("The formal charge must be between −10 and +10 e.")
    molecule = Chem.AddHs(molecule)
    if not 2 <= molecule.GetNumAtoms() <= MAX_ATOMS:
        raise ValueError(f"Use 2–{MAX_ATOMS} atoms including hydrogens. This SMILES has {molecule.GetNumAtoms()}.")

    embedding = AllChem.ETKDGv3()
    embedding.randomSeed = SEED
    embedding.enforceChirality = True
    embedding.timeout = 10
    if AllChem.EmbedMolecule(molecule, embedding) < 0:
        embedding.useRandomCoords = True
        if AllChem.EmbedMolecule(molecule, embedding) < 0:
            raise ValueError("RDKit could not generate a 3D conformer for this SMILES. Import XYZ coordinates instead.")

    parts = Chem.GetMolFrags(molecule)
    if len(parts) > 1:
        # Separate overlapping embedded fragments BEFORE force-field minimization to avoid clashes.
        conf = molecule.GetConformer()
        shifted = _separate_fragments(conf.GetPositions(), parts)
        for idx, xyz in enumerate(shifted):
            conf.SetAtomPosition(idx, (float(xyz[0]), float(xyz[1]), float(xyz[2])))

    method = "ETKDGv3"
    if AllChem.MMFFHasAllMoleculeParams(molecule):
        AllChem.MMFFOptimizeMolecule(molecule, maxIters=500)
        method += " and up to 500 MMFF94 optimization iterations"
    elif AllChem.UFFHasAllMoleculeParams(molecule):
        AllChem.UFFOptimizeMolecule(molecule, maxIters=500)
        method += " and up to 500 UFF optimization iterations"

    coords = molecule.GetConformer().GetPositions()
    source = f"3D conformer generated from {canonical} with RDKit {rdBase.rdkitVersion}, {method}, seed {SEED}."
    if len(parts) > 1:
        coords = _separate_fragments(coords, parts)
        source += " Disconnected fragments start 3.5 Å apart along x."
    coords -= coords.mean(axis=0)
    if not np.isfinite(coords).all():
        raise ValueError("RDKit returned invalid coordinates. Import XYZ coordinates instead.")
    diffs = coords[:, None, :] - coords[None, :, :]
    dist2 = np.sum(diffs * diffs, axis=-1)
    np.fill_diagonal(dist2, np.inf)
    if float(dist2.min()) < 1e-8:
        raise ValueError("Generated conformer has overlapping atoms. Import XYZ coordinates instead.")

    elements = [atom.GetSymbol() for atom in molecule.GetAtoms()]
    radicals = sum(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms())
    total_electrons = sum(atom.GetAtomicNum() for atom in molecule.GetAtoms()) - charge
    max_mult = 10 if total_electrons % 2 == 1 else 11
    multiplicity = min(max_mult, radicals + 1) if radicals > 0 and (total_electrons - radicals) % 2 == 0 else (2 if total_electrons % 2 == 1 else 1)
    formula = Formula.from_list(elements).format('hill')
    return {
        "id": "smiles-" + hashlib.sha256(canonical.encode()).hexdigest()[:16],
        "name": canonical if len(canonical) <= 32 else "SMILES molecule",
        "formula": formula,
        "charge": charge,
        "multiplicity": multiplicity,
        "elements": elements,
        "coordinates": coords.round(8).tolist(),
        "smiles": canonical,
        "source": source,
    }
