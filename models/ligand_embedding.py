"""Export SMILES or cache ShEPhERD ligand profiles with CLI paths."""
"""
python -u models/ligand_embedding.py \
  --mode export-smiles \
  --input-dir data/LP_PDBBind_train \
  --output-dir data/LP_PDBBind_train

python -u models/ligand_embedding.py \
  --mode smiles \
  --input-dir data/LP_PDBBind_train \
  --output-dir data/LP_PDBBind_train/shepherd_embeddings/
"""
import argparse
import csv
import hashlib
import logging
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

# Running `python models/ligand_embedding.py` puts models/ on sys.path first.
# Add the project root so we can use the same helpers as protein_embedding.py.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from utils.utils import LIGAND_FIELDS


logger = logging.getLogger(__name__)
DEFAULT_PHARM_SETTINGS = {
    "multi_vector": False,
    "check_access": False,
    "scale": 1.0,
}
MANIFEST_FIELDS = (
    "complex_id", "ligand_path", "smiles", "profile_path", "profile_source",
    "status", "n_atoms", "n_pharms", "error",
)


def read_ligand(sdf_path, *, remove_hs):
    """Read a single ligand record from a dataset SDF."""
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=remove_hs, sanitize=True)
    if len(supplier) != 1 or supplier[0] is None:
        raise ValueError(f"Expected exactly one valid ligand in {sdf_path}")
    return supplier[0]


def optional_tensor(value):
    """Convert numeric profile fields to CPU tensors accepted by torch.load."""
    return None if value is None else torch.as_tensor(np.asarray(value).copy()).cpu()


def resolve_pharm_settings(overrides=None):
    """Validate the dataset-wide settings shared by training and inference."""
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError("shepherd.pharmacophores must be a mapping")
    unknown = set(overrides) - set(DEFAULT_PHARM_SETTINGS)
    if unknown:
        raise ValueError(f"Unsupported shepherd.pharmacophores keys: {sorted(map(str, unknown))}")

    settings = {**DEFAULT_PHARM_SETTINGS, **overrides}
    for key in ("multi_vector", "check_access"):
        if type(settings[key]) is not bool:
            raise ValueError(f"shepherd.pharmacophores.{key} must be true or false")
    scale = settings["scale"]
    if type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("shepherd.pharmacophores.scale must be a finite positive number")
    settings["scale"] = float(scale)
    return settings


def extract_pharmacophore_fields(mol, *, pharm_settings=None):
    """Extract feature tensors and their original RDKit atom IDs together."""
    from shepherd_score.pharm_utils.pharmacophore import get_pharmacophores
    from shepherd_score.score.constants import P_TYPES

    # Extract from the final centered molecule whose atom_positions and
    # molblock will also be saved. All four fields use the same row order.
    settings = {
        **resolve_pharm_settings(pharm_settings),
        "exclude": [],          # Atom-index exclusions are molecule-specific.
        "priority_atoms": None,  # No scaffold constraint is applied in this pipeline.
        "return_atom_ids": True, # Every cached feature needs its member atom IDs.
    }
    features = get_pharmacophores(mol, **settings)
    n_pharms = len(features.types)
    if features.atom_ids is None or len(features.atom_ids) != n_pharms:
        raise ValueError("Expected one atom membership list per pharmacophore")
    if features.positions.shape != (n_pharms, 3) or features.vectors.shape != (n_pharms, 3):
        raise ValueError("Pharmacophore coordinates and directions must match the feature count")

    # Lists of Python integers serialize cleanly and preserve variable group
    # sizes, including multi-atom rings. These are zero-based molecule indices.
    atom_ids = [sorted(int(index) for index in group) for group in features.atom_ids]
    if any(not 0 <= index < mol.GetNumAtoms() for group in atom_ids for index in group):
        raise ValueError("Pharmacophore member atom is outside the saved molecule")

    return {
        "pharm_types": optional_tensor(features.types),
        "pharm_positions": optional_tensor(features.positions),
        "pharm_directions": optional_tensor(features.vectors),
        "pharm_atom_ids": atom_ids,
        "pharm_type_names": list(P_TYPES),
        "pharm_settings": settings,
        "n_pharms": n_pharms,
    }


def extract_profile(mol, source, *, pharm_settings=None):
    """Save the profile and centering translation without changing input geometry."""
    # Profile extraction uses molecular features. Model weights are only needed
    # if we later use ShEPhERD to generate new molecules.
    from shepherd.interaction_profile import extract_interaction_profile

    positions_before = mol.GetConformer().GetPositions().copy()
    profile = extract_interaction_profile(mol, xtb_optimize=False, center=True)
    if profile is None or profile.mol is None or not profile.mol.GetNumConformers():
        raise RuntimeError("ShEPhERD profile extraction failed")

    positions = profile.mol.GetConformer().GetPositions()
    offset = np.asarray(profile.com_before_centering, dtype=np.float64)
    if offset.size != 3 or not np.isfinite(offset).all():
        raise ValueError("Expected a finite 3D centering offset")
    offset = offset.reshape(3)

    # Every coordinate field in the cache uses the centered ligand frame. For
    # bound profiles, adding this offset restores the crystallographic frame.
    np.testing.assert_allclose(
        positions + offset, positions_before, atol=1e-3, rtol=0,
        err_msg="Profile extraction changed atom order or input geometry",
    )
    payload = {
        "format_version": 2 if source == "smiles" else 1,
        "profile_source": source,
        "xtb_optimize": False,
        "centered": True,
        "smiles": str(profile.smiles),
        "molblock": Chem.MolToMolBlock(profile.mol),
        "atom_positions": torch.tensor(positions, dtype=torch.float32),
        "n_atoms": int(profile.n_atoms),
        "neutralize_esp": bool(profile.neutralize_esp),
        "com_before_centering": torch.tensor(offset, dtype=torch.float32),
        "condition_atoms": optional_tensor(getattr(profile, "condition_atoms", None)),
    }
    # Use the direct extract for both the pharmacophore tensors and their
    # memberships. Mixing them with profile.pharm_* could pair different rows.
    payload.update(extract_pharmacophore_fields(profile.mol, pharm_settings=pharm_settings))
    for name in LIGAND_FIELDS:
        # Atom coordinates live on the RDKit molecule, rather than as a
        # separate InteractionProfile attribute.
        if name not in payload:
            payload[name] = optional_tensor(getattr(profile, name))
    return payload


def profile_from_bound_sdf(sdf_path, *, pharm_settings=None):
    """Extract features from the deposited ligand pose for the distance baseline."""
    mol = read_ligand(sdf_path, remove_hs=False)
    if not mol.GetNumConformers() or not mol.GetConformer().Is3D():
        raise ValueError("Expected a 3D bound conformer in the SDF")
    original = mol.GetConformer().GetPositions().copy()
    if not np.isfinite(original).all():
        raise ValueError("Bound SDF contains nonfinite coordinates")

    # Place any missing hydrogens while preserving the coordinates and order
    # of all atoms already present in the bound SDF.
    mol = Chem.AddHs(mol, addCoords=True)
    np.testing.assert_allclose(
        mol.GetConformer().GetPositions()[:len(original)], original, atol=1e-6, rtol=0,
        err_msg="Adding hydrogens changed the bound input pose",
    )
    payload = extract_profile(mol, "bound_sdf", pharm_settings=pharm_settings)
    payload.update(
        source_sdf=str(sdf_path.resolve()),
        source_sha256=hashlib.sha256(sdf_path.read_bytes()).hexdigest(),
        source_atom_count=len(original),
    )
    return payload


def profile_from_smiles(smiles, *, seed=42, pharm_settings=None):
    """Build the same unposed ligand features for student training and inference."""
    graph = Chem.MolFromSmiles(smiles.strip())
    if graph is None or not graph.GetNumAtoms():
        raise ValueError("Expected a valid, nonempty SMILES string")
    if len(Chem.GetMolFrags(graph)) != 1:
        raise ValueError("Expected a single connected ligand SMILES")

    # Generate 3D coordinates from the molecular graph, independent of any SDF
    # conformer. Canonical atom order makes the protocol consistent for
    # equivalent SMILES spellings. Isomeric SMILES preserves defined stereo.
    canonical = Chem.MolToSmiles(graph, isomericSmiles=True)
    mol = Chem.AddHs(Chem.MolFromSmiles(canonical))
    settings = AllChem.ETKDGv3()
    settings.randomSeed = seed
    if AllChem.EmbedMolecule(mol, settings) < 0:
        raise ValueError("RDKit could not generate a conformer from SMILES")

    # The generated conformer has no position relative to a protein. Its
    # centering offset applies only to the generated ligand coordinate frame.
    payload = extract_profile(mol, "smiles", pharm_settings=pharm_settings)
    if payload["n_pharms"] == 0:
        raise ValueError("The ligand adapter requires at least one pharmacophore")
    payload.update(
        source_smiles=canonical,
        conformer_method="ETKDGv3",
        conformer_seed=seed,
        rdkit_version=rdBase.rdkitVersion,
    )
    return payload


def save_atomic(path, write):
    """Write a complete file before replacing the final cache or manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, fieldnames, rows):
    def write(temporary):
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    save_atomic(path, write)


def find_sdf_inputs(data_dir):
    """Use the same per-complex directory and filename convention as the loader."""
    inputs = {}
    for path in sorted(data_dir.rglob("*_ligand.sdf")):
        complex_id = path.parent.name
        if path.is_file() and path.stem == f"{complex_id}_ligand":
            if complex_id in inputs:
                raise ValueError(f"Duplicate ligand ID {complex_id}: {inputs[complex_id]} and {path}")
            inputs[complex_id] = path
    return inputs


def read_smiles_inputs(smiles_csv):
    """Read molecular identities for v2 without opening any SDF or PDB."""
    entries = {}
    with smiles_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"complex_id", "smiles"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected complex_id and smiles columns in {smiles_csv}")
        for row in reader:
            complex_id = (row["complex_id"] or "").strip()
            smiles = (row["smiles"] or "").strip()
            if not complex_id or complex_id in {".", ".."} or any(c in complex_id for c in "/\\"):
                raise ValueError(f"Invalid complex ID on line {reader.line_num}")
            if complex_id in entries or not smiles:
                raise ValueError(f"Duplicate complex ID or missing SMILES on line {reader.line_num}")
            entries[complex_id] = smiles
    return entries


def export_smiles(inputs, destination):
    """Build a SMILES table from SDF molecular graphs without using their poses."""
    rows = []
    for complex_id, path in inputs.items():
        try:
            graph = read_ligand(path, remove_hs=True)
            rows.append({"complex_id": complex_id, "smiles": Chem.MolToSmiles(graph, isomericSmiles=True)})
        except (OSError, ValueError, RuntimeError):
            logger.exception("Could not export SMILES for %s", complex_id)

    if not rows:
        raise RuntimeError("No valid SMILES records were exported")
    write_csv(destination, ("complex_id", "smiles"), rows)
    logger.info("Wrote %d/%d SMILES to %s", len(rows), len(inputs), destination)
    return int(len(rows) < len(inputs))


def run(input_dir, output_dir, *, mode, complex_ids=(), smiles_csv=None,
        seed=42, pharm_settings=None):
    data_dir = Path(input_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise NotADirectoryError(data_dir)
    if smiles_csv is not None:
        csv_path = Path(smiles_csv).expanduser().resolve()
    elif mode == "export-smiles":
        csv_path = output_dir / ("ligand_smiles.pilot.csv" if complex_ids else "ligand_smiles.csv")
    else:
        csv_path = data_dir / "ligand_smiles.csv"

    # Training profiles use the molecular identity CSV rather than a bound pose.
    inputs = read_smiles_inputs(csv_path) if mode == "smiles" else find_sdf_inputs(data_dir)
    if complex_ids:
        unavailable = sorted(set(complex_ids) - inputs.keys())
        if unavailable:
            location = csv_path if mode == "smiles" else data_dir
            raise ValueError(f"Missing requested IDs {unavailable} in {location}")
        inputs = {cid: inputs[cid] for cid in dict.fromkeys(complex_ids)}
    if not inputs:
        raise ValueError(f"No ligand inputs found for {mode} mode")
    if mode == "export-smiles":
        return export_smiles(inputs, csv_path)

    if mode == "smiles" and not 0 <= seed <= 2**31 - 1:
        raise ValueError("--seed must be between 0 and 2147483647")
    pharm_settings = resolve_pharm_settings(pharm_settings)
    logger.info("Pharmacophore settings: %s", pharm_settings)

    rows = []
    for number, (complex_id, value) in enumerate(inputs.items(), 1):
        destination = output_dir / complex_id / f"{complex_id}_ligand.pt"
        row = {
            "complex_id": complex_id,
            "ligand_path": str(value.resolve()) if mode == "bound" else "",
            "smiles": value if mode == "smiles" else "",
            "profile_path": "",
            "profile_source": "smiles" if mode == "smiles" else "bound_sdf",
            "status": "failed",
            "n_atoms": None,
            "n_pharms": None,
            "error": "",
        }

        try:
            if mode == "smiles":
                payload = profile_from_smiles(value, seed=seed, pharm_settings=pharm_settings)
            else:
                payload = profile_from_bound_sdf(value, pharm_settings=pharm_settings)
            save_atomic(destination, lambda path: torch.save(payload, path))
            row.update(profile_path=str(destination), status="completed", smiles=payload["smiles"],
                       n_atoms=payload["n_atoms"], n_pharms=payload["n_pharms"])
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            logger.exception("Failed: %s", complex_id)

        rows.append(row)
        logger.info("[%d/%d] %s: %s", number, len(inputs), complex_id, row["status"])

    # A pilot has its own manifest so it cannot replace the full batch index.
    manifest = output_dir / ("manifest.pilot.csv" if complex_ids else "manifest.csv")
    write_csv(manifest, MANIFEST_FIELDS, rows)
    completed = sum(row["status"] == "completed" for row in rows)
    logger.info("Saved %d/%d profiles. Manifest: %s", completed, len(rows), manifest)
    return int(completed != len(rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="Dataset root.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output root for CSV or profiles.")
    parser.add_argument("--mode", choices=("bound", "smiles", "export-smiles"), default="bound")
    parser.add_argument("--complex-id", action="append", default=[], help="Select an ID. Repeat to select more.")
    parser.add_argument("--smiles-csv", type=Path, help="Explicit CSV path for SMILES input or export.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multi-vector", action="store_true")
    parser.add_argument("--check-access", action="store_true")
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    raise SystemExit(run(
        args.input_dir, args.output_dir, mode=args.mode, complex_ids=args.complex_id,
        smiles_csv=args.smiles_csv, seed=args.seed,
        pharm_settings=dict(multi_vector=args.multi_vector, check_access=args.check_access, scale=args.scale),
    ))
