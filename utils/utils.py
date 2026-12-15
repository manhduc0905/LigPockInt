"""Shared configuration, residue mapping, and PLIP label preparation.

Read the sections in order for a new dataset:
1. Load project configuration.
2. Resolve SaProt rows to the original PDB (legacy checkpoints only).
3. Read the selected PLIP binding site and its typed contacts.
4. Recover ShEPhERD feature membership from a ligand profile.
5. Transfer PLIP atom endpoints from the bound SDF to a SMILES-derived profile.

Functions that need RDKit, PyTorch, Biopython or PLIP import them when called.
"""

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import NamedTemporaryFile


# Project configuration and shared fields

PROJECT_ROOT = Path(__file__).resolve().parents[1]


LIGAND_FIELDS = (
    "pharm_types",
    "pharm_positions",
    "pharm_directions",
    "surface",
    "electrostatics",
    "atom_positions",
    "partial_charges",
)


# Preserve the shared set for name membership. Numeric feature IDs use the
# ordered P_TYPES tuple supplied by shepherd-score inside the feature helper.
P_TYPES = {
    "Acceptor", "Donor", "Aromatic", "Hydrophobe", "Halogen",
    "Cation", "Anion", "ZnBinder", "Dummy",
}

# PLIP binding sites, contacts and bound atom IDs
# Lacking PLIP reported interaction types:

# pi-cation
# water bridge
# halogen bond
# metal coordination

# These groups need a defined interaction rule, cannot map directly based on 
# pharmacophore alone

SUPPORTED = {
    "hydrophobic_interaction": "HYDROPHOBIC",
    "hydrogen_bond": "HBOND",
    "salt_bridge": "SALT_BRIDGE",
    "pi_stack": "PI_STACK",
}


def project_path(value):
    """Resolve relative configuration paths from the project root."""
    path = Path(value).expanduser()
    return (
        path if path.is_absolute() else PROJECT_ROOT / path
    ).resolve()


def load_config(path):
    """Load a YAML configuration with a dataset folder."""
    import yaml

    with Path(path).open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    if (
        not isinstance(cfg, dict)
        or not isinstance(cfg.get("data"), str)
        or not cfg["data"].strip()
    ):
        raise ValueError("Configuration needs a nonempty 'data' path")

    return cfg


# Protein residue mapping for legacy SaProt caches

def unique_subsequence_indices(query, source, *, pca_indices=()):
    """Return the unique ordered match, allowing Q/E at explicit PCA positions."""
    if not query:
        raise ValueError("Foldseek returned an empty amino-acid sequence")
    pca_indices = frozenset(pca_indices)

    def greedy_match(letters, indices):
        source_indices = iter(indices)
        positions = []
        for aa in letters:
            for index in source_indices:
                if source[index] == aa or (index in pca_indices and aa in {"Q", "E"}):
                    positions.append(index)
                    break
            else:
                raise ValueError("Foldseek sequence does not match the PDB residue sequence. "
                                 "Check residue normalization, missing atoms, and preprocessing.")
        return positions

    # The leftmost and rightmost matches bound all possible ordered matches.
    # If they disagree, the sequence alone cannot identify residue rows.
    left = greedy_match(query, range(len(source)))
    right = greedy_match(reversed(query), range(len(source) - 1, -1, -1))
    if left != right[::-1]:
        raise ValueError("Ambiguous residue mapping: multiple PDB residues can match "
                         "the Foldseek sequence. Obtain explicit residue indices or "
                         "prepare the same unambiguous structure for both tools.")
    return left


def build_residue_table(
    pdb_path, parsed_seqs, embeddings_by_chain, chain_order=None, *, allow_missing_ca=False,
    foldseek_residue_ids=None,
):
    """Map embedding rows to Cα coordinates in the declared chain order.

    parsed_seqs is get_struc_seq's {chain: (aa_seq, 3di_seq, combined_seq)}.
    embeddings_by_chain maps each chain to a [num_residues, embedding_dim] matrix.
    Coordinates are source-PDB CA coordinates, in Angstroms. X is a literal
    unknown-amino-acid symbol, not an alignment wildcard. Explicit PCA residues
    accept either Q or E while retaining their original PDB identifiers.

    With allow_missing_ca=True, residues without Cα participate in the sequence
    mapping. Matched residues without coordinates are omitted from the table.
    The embedding_row column always indexes the original concatenated embeddings.

    foldseek_residue_ids optionally maps a chain to verified PDB residue IDs in
    embedding order. Each ID is (hetero flag, residue number, insertion code),
    using Biopython's IDs, including spaces. Use IDs recorded during extraction,
    never IDs inferred from an ambiguous sequence diff. Other chains use unique
    sequence matching.
    """
    import pandas as pd
    from Bio.Data.PDBData import protein_letters_3to1_extended
    from Bio.PDB import PDBParser
    from Bio.PDB.Atom import DisorderedAtom
    from Bio.PDB.Polypeptide import is_aa

    structure = PDBParser(QUIET=True).get_structure("protein", str(pdb_path))
    if len(structure) != 1:
        raise ValueError("Use the same single-model PDB for Foldseek and this helper")
    model = next(iter(structure))
    order = list(parsed_seqs) if chain_order is None else list(chain_order)
    if (len(order) != len(set(order)) or set(order) != set(parsed_seqs)
        or set(order) != set(embeddings_by_chain)):
        raise ValueError("Chain order, parsed sequences and embedding keys must agree")
    if not order:
        raise ValueError("No protein chains supplied")
    foldseek_residue_ids = {} if foldseek_residue_ids is None else foldseek_residue_ids
    if set(foldseek_residue_ids) - set(order):
        raise ValueError("Explicit residue IDs contain chains absent from the embeddings")

    rows, offset, embedding_dim = [], 0, None
    for chain_id in order:
        if chain_id not in model:
            raise ValueError(f"Chain {chain_id!r} is absent from the PDB")
        sequence, structural, combined = parsed_seqs[chain_id]
        sequence = sequence.upper()
        if (len(sequence) != len(structural) or len(combined) != 2*len(sequence)
            or combined[::2] != sequence or combined[1::2] != structural.lower()):
            raise ValueError(f"Inconsistent AA/3Di/combined sequences for chain {chain_id!r}")
        embeddings = embeddings_by_chain[chain_id]
        if embeddings.ndim != 2 or embeddings.shape[0] != len(sequence):
            raise ValueError(f"Chain {chain_id!r}: expected [{len(sequence)}, d], "
                             f"got {tuple(embeddings.shape)}. Remove special/padding "
                             "tokens; do not mean-pool or silently truncate.")
        if embedding_dim is None:
            embedding_dim = embeddings.shape[1]
        if embeddings.shape[1] != embedding_dim:
            raise ValueError("Embedding dimensions differ between chains")

        candidates = []
        pca_indices = set()
        for residue in model[chain_id]:
            name = residue.get_resname().strip().upper()
            # DAL uses A for matching. The output still keeps its D-alanine
            # identity. Check it here before the candidate is filtered out.
            if not (is_aa(residue, standard=False) or name in {"PCA", "UNK", "DAL"}):
                continue
            if "CA" not in residue and not allow_missing_ca:
                continue
            if residue.is_disordered() == 2:
                raise ValueError(f"Resolve alternate residue identities/CA conformers "
                                 f"for chain {chain_id!r}, residue {residue.id}, "
                                 "then rerun Foldseek and SaProt on that same structure")
            if name == "PCA":
                pca_indices.add(len(candidates))
            aa = "A" if name == "DAL" else protein_letters_3to1_extended.get(name, "X")
            candidates.append((residue, aa))

        pdb_sequence = "".join(aa for _, aa in candidates)
        try:
            if chain_id in foldseek_residue_ids:
                candidate_by_id = {residue.id: i for i, (residue, _) in enumerate(candidates)}
                ids = [tuple(residue_id) for residue_id in foldseek_residue_ids[chain_id]]
                if len(ids) != len(sequence) or any(key not in candidate_by_id for key in ids):
                    raise ValueError("Explicit residue IDs must identify one candidate per embedding row")
                positions = [candidate_by_id[key] for key in ids]
                if any(a >= b for a, b in zip(positions, positions[1:])):
                    raise ValueError("Explicit residue IDs must be unique and in PDB chain order")
                for aa, index in zip(sequence, positions):
                    if pdb_sequence[index] != aa and not (index in pca_indices and aa in {"Q", "E"}):
                        raise ValueError(f"Explicit residue ID {candidates[index][0].id} disagrees with sequence")
            else:
                positions = unique_subsequence_indices(
                    sequence, pdb_sequence, pca_indices=pca_indices,
                )
        except ValueError as error:
            raise ValueError(f"Chain {chain_id!r}: {error}") from error

        if chain_id in foldseek_residue_ids:
            alignment = "explicit_ids"
        elif len(sequence) < len(pdb_sequence):
            alignment = "unique_subsequence"
        elif sequence == pdb_sequence:
            alignment = "exact"
        else:
            alignment = "normalized"

        # Omit missing coordinates only after matching. Later rows retain
        # their original indices in the concatenated SaProt tensor.
        for local_row, source_index in enumerate(positions):
            residue, aa = candidates[source_index]
            if "CA" not in residue:
                continue
            ca = residue["CA"]
            if isinstance(ca, DisorderedAtom) and len(ca.disordered_get_list()) > 1:
                raise ValueError(f"Resolve alternate residue identities/CA conformers "
                                 f"for chain {chain_id!r}, residue {residue.id}, "
                                 "then rerun Foldseek and SaProt on that same structure")
            rows.append({
                "embedding_row": offset + local_row,
                "chain_embedding_row": local_row,
                "chain_id": chain_id,
                "residue_number": int(residue.id[1]),
                "insertion_code": residue.id[2].strip(),
                "residue_name": residue.get_resname().strip(),
                "aa": aa,
                "foldseek_aa": sequence[local_row],
                "foldseek_3di": structural[local_row],
                "x": float(ca.coord[0]), "y": float(ca.coord[1]), "z": float(ca.coord[2]),
                "ca_atom_serial": int(ca.get_serial_number()),
                "hetero_flag": residue.id[0].strip(),
                "pdb_candidate_row": source_index,
                "alignment": alignment,
            })
        offset += len(sequence)
    if not rows:
        raise ValueError("No mapped protein residues have Cα coordinates")
    table = pd.DataFrame(rows)
    if table.duplicated(["chain_id", "residue_number", "insertion_code"]).any():
        raise ValueError("Source residue identifiers are not unique; inspect hetero residues")
    return table


def _site_id(site):
    return ":".join(
        site.findtext(f"identifiers/{field}", "").strip()
        for field in ("hetid", "chain", "position")
    )


def _require_ligand_site(root, ligand_id):
    """Select one PLIP site whose atom references belong to one ligand residue."""
    sites = [site for site in root.findall("bindingsite") if _site_id(site) == ligand_id]
    if len(sites) != 1:
        raise ValueError(f"Expected one site for {ligand_id}; found {len(sites)}")
    site = sites[0]
    if site.findtext("identifiers/composite", "False").strip().lower() == "true":
        raise ValueError("Composite ligands need explicit member/atom mappings")
    return site


def ligand_sites(report_xml):
    """List the ligand IDs in a PLIP report for inspection."""
    root = ET.parse(report_xml).getroot()
    return [_site_id(site) for site in root.findall("bindingsite")]


def tokenize_plip(xml_path, ligand_id, residue_to_index=None, group_to_feature=None):
    """Return tokens, per-interaction token blocks, records, and skipped types.

    residue_to_index: {(chain, residue_number, residue_name): SaProt_row}
    group_to_feature: {(ligand_role, tuple(sorted(PLIP_atom_ids))): feature_row}
    Maps must be defined from the full encoder inputs, not only positive contacts.
    Residue insertion-code ambiguities must be resolved with source atom mappings
    before building residue_to_index. This simple sample rejects composite sites.
    """
    root = ET.parse(xml_path).getroot()
    site = _require_ligand_site(root, ligand_id)
    container = site.find("interactions")
    if container is None:
        raise ValueError("PLIP site has no interactions element")
    records, skipped = [], set()

    def boolean(value):
        if value not in ("True", "False"):
            raise ValueError(f"Expected PLIP boolean, got {value!r}")
        return value == "True"

    for group in container:
        for contact in group:
            if contact.tag not in SUPPORTED:
                skipped.add(contact.tag)
                continue
            text = lambda key: contact.findtext(key, "").strip()
            residue = (text("reschain"), int(text("resnr")), text("restype"))
            interaction = SUPPORTED[contact.tag]
            protein_role = ligand_role = "NA"
            site_type, subtype = "NA", "NA"

            if interaction == "HBOND":
                protein_donor = boolean(text("protisdon"))
                lig_key, prot_key = (("acceptoridx", "donoridx") if protein_donor
                                     else ("donoridx", "acceptoridx"))
                ligand_atoms, protein_atoms = (int(text(lig_key)),), (int(text(prot_key)),)
                protein_role = "DONOR" if protein_donor else "ACCEPTOR"
                ligand_role = "ACCEPTOR" if protein_donor else "DONOR"
                site_type = "SIDECHAIN" if boolean(text("sidechain")) else "BACKBONE"
            elif interaction == "HYDROPHOBIC":
                ligand_atoms, protein_atoms = (int(text("ligcarbonidx")),), (int(text("protcarbonidx")),)
                ligand_role = "HYDROPHOBIC"
            else:
                ligand_atoms = tuple(sorted({int(a.text) for a in contact.findall("lig_idx_list/idx")}))
                protein_atoms = tuple(sorted({int(a.text) for a in contact.findall("prot_idx_list/idx")}))
                if interaction == "SALT_BRIDGE":
                    positive = boolean(text("protispos"))
                    protein_role = "POSITIVE" if positive else "NEGATIVE"
                    ligand_role = "NEGATIVE" if positive else "POSITIVE"
                else:
                    ligand_role, subtype = "AROMATIC", text("type")
            if not ligand_atoms or not protein_atoms:
                raise ValueError(f"Missing atom references in {contact.tag}")
            records.append(dict(
                residue=residue, ligand_atoms=ligand_atoms, protein_atoms=protein_atoms,
                interaction=interaction, protein_role=protein_role, ligand_role=ligand_role,
                site=site_type, subtype=subtype,
                # Keep native geometry/fields for later extension and auditing.
                raw_xml=ET.tostring(contact, encoding="unicode"),
            ))

    records.sort(key=lambda r: (r["residue"], r["ligand_atoms"], r["interaction"],
                                r["protein_atoms"], r["raw_xml"]))
    blocks = []
    for r in records:
        residue, atoms = r["residue"], r["ligand_atoms"]
        res_ref = (residue_to_index[residue] if residue_to_index is not None
                   else ":".join(map(str, residue)))
        group_key = (r["ligand_role"], atoms)
        lig_ref = (group_to_feature[group_key] if group_to_feature is not None
                   else ",".join(map(str, atoms)))
        blocks.append([
            "<INTERACTION>",
            "<RES_PTR>" if residue_to_index is not None else "<PDB_RES>", str(res_ref),
            "<FEATURE_PTR>" if group_to_feature is not None else "<PDB_LIG_ATOMS>", str(lig_ref),
            "<TYPE>", r["interaction"], "<PROTEIN_ROLE>", r["protein_role"],
            "<LIGAND_ROLE>", r["ligand_role"], "<SITE>", r["site"],
            "<SUBTYPE>", r["subtype"], "</INTERACTION>",
        ])
    tokens = ["<PROFILE>"] + [token for block in blocks for token in block] + ["</PROFILE>"]
    return dict(tokens=tokens, blocks=blocks, records=records, skipped_types=sorted(skipped))


def map_plip_ligand_atoms(xml_path, ligand_id, mol, world_positions, tolerance=0.02):
    """Map PLIP report IDs to profile heavy atoms using element + unchanged pose.

    PLIP's own parser/Mapper resolves its report IDs, avoiding assumptions about
    PDB serial numbers. Fails on ambiguous, missing, shifted or extra heavy atoms.
    """
    import numpy as np
    import pandas as pd
    from plip.basic import config
    from plip.structure.preparation import PDBComplex

    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()
    _require_ligand_site(root, ligand_id)
    analyzed_pdb = Path(root.findtext("pdbfile", ""))
    if not analyzed_pdb.is_file():
        relative = xml_path.parent / analyzed_pdb
        if not relative.is_file():
            raise FileNotFoundError(f"PLIP's analyzed PDB is unavailable: {analyzed_pdb}")
        analyzed_pdb = relative

    # Restore global settings after reproducing the report's parser/numbering.
    previous = config.NOHYDRO, config.NOFIX, config.MODEL
    config.NOHYDRO = True
    config.NOFIX = False
    config.MODEL = int(root.findtext("model", "1"))
    try:
        complex_ = PDBComplex()
        complex_.output_path = str(xml_path.parent)
        complex_.load_pdb(str(analyzed_pdb))
        target = tuple(ligand_id.split(":"))
        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        elements = np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in heavy])
        rows, used = [], set()
        for atom in complex_.protcomplex:
            residue = atom.OBAtom.GetResidue()
            key = (residue.GetName().strip(), residue.GetChain().strip(), str(residue.GetNum()))
            if key != target or atom.atomicnum <= 1:
                continue
            distance = np.linalg.norm(np.asarray(world_positions)[heavy] - atom.coords, axis=1)
            candidates = np.flatnonzero((elements == atom.atomicnum) & (distance < tolerance))
            if len(candidates) != 1 or heavy[int(candidates[0])] in used:
                raise ValueError("Ligand atom mapping is missing or ambiguous; check source pose")
            i = heavy[int(candidates[0])]
            used.add(i)
            rows.append({
                "plip_atom_id": int(complex_.Mapper.mapid(atom.idx, mtype="protein")),
                "profile_atom_index": i,
                "element": mol.GetAtomWithIdx(i).GetSymbol(),
                "coordinate_error_angstrom": float(distance[int(candidates[0])]),
            })
        if used != set(heavy):
            raise ValueError("PLIP and profile do not contain the same ligand heavy atoms")
        return pd.DataFrame(rows), str(analyzed_pdb)
    finally:
        config.NOHYDRO, config.NOFIX, config.MODEL = previous


def successful_report(data_dir, complex_id):
    """Follow the report path selected by the batch PLIP pipeline."""
    with (data_dir / "plip_summary.tsv").open(encoding="utf-8", newline="") as handle:
        reports = [row["report_xml"] for row in csv.DictReader(handle, delimiter="\t")
                   if row["complex_id"] == complex_id and row["status"] in {"completed", "reused"}]
    if len(reports) != 1 or not reports[0]:
        raise ValueError(f"Expected one successful PLIP report for {complex_id}; use --report-xml to select one")
    return reports[0]


# ShEPhERD coordinates and feature membership

def load_ligand_geometry(profile):
    """Restore saved exact coordinates, then undo the profile's translation."""
    import numpy as np
    from rdkit import Chem

    mol = Chem.MolFromMolBlock(profile["molblock"], removeHs=False)
    if mol is None:
        raise ValueError("Cannot read saved profile molecule")
    xyz = np.asarray(profile["atom_positions"], dtype=float)
    if xyz.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid saved atom coordinates")
    for i, position in enumerate(xyz):
        mol.GetConformer().SetAtomPosition(i, position)
    offset = np.asarray(profile["com_before_centering"], dtype=float).reshape(3)
    if not profile.get("centered", False):
        raise ValueError("This helper expects the centered profiles saved by our extractor")
    world = {name: np.asarray(profile[name], dtype=float) + offset
             for name in ("atom_positions", "pharm_positions", "surface")
             if profile.get(name) is not None}
    world["pharm_directions"] = np.asarray(profile["pharm_directions"], dtype=float)
    return mol, world


def recover_pharmacophore_membership(mol, profile):
    """Read row-aligned atom membership, or recover it for an older cache."""
    import numpy as np

    types = np.asarray(profile["pharm_types"])
    positions = np.asarray(profile["pharm_positions"])
    directions = np.asarray(profile["pharm_directions"])
    if types.ndim != 1 or positions.shape != (len(types), 3) or directions.shape != positions.shape:
        raise ValueError("Invalid saved pharmacophore shapes")

    # New caches wrote the memberships and feature tensors in one call.
    # Read them directly so no geometry-based feature rematching is needed.
    if "pharm_atom_ids" in profile:
        memberships = profile["pharm_atom_ids"]
        names = profile["pharm_type_names"]
        if len(memberships) != len(types):
            raise ValueError("Saved atom memberships do not match pharmacophore rows")
        rows = []
        for row, (kind, atom_ids) in enumerate(zip(types, memberships)):
            if kind != int(kind) or not 0 <= int(kind) < len(names):
                raise ValueError(f"Invalid pharmacophore type ID at row {row}")
            if any(type(index) is not int or not 0 <= index < mol.GetNumAtoms() for index in atom_ids):
                raise ValueError(f"Invalid atom membership at pharmacophore row {row}")
            rows.append({
                "feature_row": row,
                "type_id": int(kind),
                "type_name": names[int(kind)],
                "profile_atom_indices": list(atom_ids),
            })
        return rows, profile["pharm_settings"]

    # Legacy caches lack membership. Try the known extractor settings and
    # require a unique match to their saved feature types and coordinates.
    from shepherd_score.pharm_utils.pharmacophore import get_pharmacophores
    from shepherd_score.score.constants import P_TYPES

    for multi_vector in (False, True):
        for check_access in (False, True):
            generated = get_pharmacophores(
                mol, multi_vector=multi_vector, check_access=check_access,
                return_atom_ids=True,
            )
            if generated.atom_ids is None or len(generated.types) != len(types):
                continue
            rows, used = [], set()
            for i, (kind, position, direction) in enumerate(zip(types, positions, directions)):
                matches = np.flatnonzero(
                    (generated.types == kind)
                    & (np.linalg.norm(generated.positions-position, axis=1) < 1e-3)
                    & (np.linalg.norm(generated.vectors-direction, axis=1) < 1e-3)
                )
                matches = [int(j) for j in matches if int(j) not in used]
                if len(matches) != 1:
                    break
                j = matches[0]
                used.add(j)
                rows.append({
                    "feature_row": i,
                    "type_id": int(kind), "type_name": P_TYPES[int(kind)],
                    "profile_atom_indices": sorted(int(a) for a in generated.atom_ids[j]),
                })
            if len(rows) == len(types):
                return rows, {"multi_vector": multi_vector, "check_access": check_access}
    raise ValueError(
        "Cannot reproduce saved pharmacophores with atom IDs. Use the original "
        "shepherd-score version/extraction settings; do not assign nearest atoms."
    )


# Transfer bound PLIP contacts to v2 pharmacophore rows

FEATURE_FOR_ROLE = {
    "DONOR": "Donor",
    "ACCEPTOR": "Acceptor",
    "HYDROPHOBIC": "Hydrophobe",
    "AROMATIC": "Aromatic",
    "POSITIVE": "Cation",
    "NEGATIVE": "Anion",
}


def heavy_graph(mol):
    """Strip ordinary hydrogens while retaining indices from the original molecule."""
    from rdkit import Chem

    tagged = Chem.Mol(mol)
    for atom in tagged.GetAtoms():
        atom.SetIntProp("_mapping_source_index", atom.GetIdx())
    graph = Chem.RemoveHs(tagged)
    if any(atom.GetAtomicNum() <= 1 for atom in graph.GetAtoms()):
        raise ValueError("This mapper requires a heavy-atom graph after removing hydrogens")
    indices = [atom.GetIntProp("_mapping_source_index") for atom in graph.GetAtoms()]
    return graph, indices


def graph_correspondences(bound, unposed, max_matches=4096):
    """Return compatible source-SDF to v2 atom maps, including symmetric matches."""
    from rdkit import Chem

    query, source_ids = heavy_graph(bound)
    target, target_ids = heavy_graph(unposed)
    if query.GetNumAtoms() == 0 or (
        Chem.MolToSmiles(query, isomericSmiles=True)
        != Chem.MolToSmiles(target, isomericSmiles=True)
    ):
        raise ValueError("Bound SDF and v2 profile differ in molecular graph, charge, or stereochemistry")

    # Enumerate every match rather than choosing a symmetry-equivalent atom
    # arbitrarily. The graph comparison needs no shared coordinate frame.
    matches = target.GetSubstructMatches(
        query, useChirality=True, uniquify=False, maxMatches=max_matches + 1,
    )
    if not matches or len(matches) > max_matches:
        raise ValueError(f"Could not enumerate all stereo-aware atom matches within the limit of {max_matches}")
    return [dict(zip(source_ids, (target_ids[index] for index in match))) for match in matches]


def map_contacts(records, plip_to_bound, atom_maps, features, v2_heavy_atoms):
    """Assign a row only if every compatible atom map gives that same feature."""
    indexed_features = [
        (feature["feature_row"], feature["type_name"],
         set(feature["profile_atom_indices"]) & v2_heavy_atoms)
        for feature in features
    ]
    contacts = []

    for record in records:
        atom_ids = record["ligand_atoms"]
        result = {key: value for key, value in record.items() if key != "raw_xml"}
        result["pharm_index"] = None
        if any(atom_id not in plip_to_bound for atom_id in atom_ids):
            result["status"] = "unresolved_plip_atom"
            contacts.append(result)
            continue

        bound_ids = [plip_to_bound[atom_id] for atom_id in atom_ids]
        result["bound_sdf_atom_indices"] = bound_ids
        role = FEATURE_FOR_ROLE[record["ligand_role"]]
        groups = {tuple(sorted(atom_map[index] for index in bound_ids)) for atom_map in atom_maps}
        feature_matches = []
        for group in sorted(groups):
            atoms = set(group)
            # A ring contact requires the same atom set; for donors,
            # acceptors and other groups, require each PLIP atom to be a
            # member of the feature. No nearest-anchor fallback is applied.
            feature_matches.append({
                row for row, name, members in indexed_features
                if name == role and (atoms == members if role == "Aromatic" else atoms <= members)
            })

        candidates = set().union(*feature_matches)
        result["v2_atom_index_sets"] = sorted(groups)
        result["candidate_feature_rows"] = sorted(candidates)
        if len(candidates) == 1 and all(matches == candidates for matches in feature_matches):
            result["status"] = "mapped"
            result["pharm_index"] = next(iter(candidates))
        else:
            result["status"] = "ambiguous_feature" if candidates else "no_compatible_feature"
        contacts.append(result)

    return contacts


def build_mapping(sdf_path, ligand_pt, report_xml, ligand_id=None, *, complex_id=None):
    """Build positive ligand-side evidence, without guessing protein row indices."""
    import numpy as np
    import torch
    from rdkit import Chem

    sdf_path, ligand_pt, report_xml = map(Path, (sdf_path, ligand_pt, report_xml))
    sites = ligand_sites(report_xml)
    if ligand_id is None:
        if len(sites) != 1:
            raise ValueError(f"Select the intended PLIP ligand with --ligand-id. Report sites: {sites}")
        ligand_id = sites[0]

    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
    if len(supplier) != 1 or supplier[0] is None or not supplier[0].GetNumConformers():
        raise ValueError(f"Expected one valid bound ligand conformer in {sdf_path}")
    bound = supplier[0]
    bound_xyz = bound.GetConformer().GetPositions()
    if not np.isfinite(bound_xyz).all():
        raise ValueError("Bound SDF has nonfinite coordinates")

    payload = torch.load(ligand_pt, map_location="cpu", weights_only=True)
    if payload.get("profile_source") != "smiles":
        raise ValueError("Specify a SMILES-derived file from shepherd_embeddings_v2")
    # Recover feature membership on the exact cached coordinates. This helper
    # accepts re-extracted membership only when types, anchors and directions
    # reproduce the cached feature rows in the ligand's own coordinate frame.
    unposed, _ = load_ligand_geometry(payload)
    features, settings = recover_pharmacophore_membership(unposed, payload)

    # Coordinates link PLIP to the bound SDF only. The second step transfers
    # atom identities to the independent conformer through graph matching.
    graph_maps = graph_correspondences(bound, unposed)
    table, analyzed_pdb = map_plip_ligand_atoms(report_xml, ligand_id, bound, bound_xyz)
    plip_to_bound = {int(row.plip_atom_id): int(row.profile_atom_index) for row in table.itertuples()}
    if len(plip_to_bound) != len(table):
        raise ValueError("PLIP atom IDs are not unique")
    v2_heavy_atoms = {atom.GetIdx() for atom in unposed.GetAtoms() if atom.GetAtomicNum() > 1}

    report = tokenize_plip(report_xml, ligand_id)
    contacts = map_contacts(report["records"], plip_to_bound, graph_maps, features, v2_heavy_atoms)
    atoms = [
        {
            "plip_atom_id": atom_id,
            "bound_sdf_atom_index": bound_id,
            "v2_atom_candidates": sorted({atom_map[bound_id] for atom_map in graph_maps}),
        }
        for atom_id, bound_id in sorted(plip_to_bound.items())
    ]
    return {
        "complex_id": complex_id,
        "ligand_id": ligand_id,
        "bound_sdf": str(sdf_path.resolve()),
        "bound_sdf_sha256": hashlib.sha256(sdf_path.read_bytes()).hexdigest(),
        "report_xml": str(report_xml.resolve()),
        "report_xml_sha256": hashlib.sha256(report_xml.read_bytes()).hexdigest(),
        "analyzed_pdb": analyzed_pdb,
        "ligand_pt": str(ligand_pt.resolve()),
        "ligand_profile_sha256": hashlib.sha256(ligand_pt.read_bytes()).hexdigest(),
        "n_graph_matches": len(graph_maps),
        "feature_settings": settings,
        "features": features,
        "atoms": atoms,
        "contacts": contacts,
        "skipped_plip_types": report["skipped_types"],
    }


# Legacy alignment for bound ligand profiles

def align_inputs(protein_pt, ligand_pt, report_xml, ligand_id, output_dir):
    """Export the legacy bound-frame alignment and its audit tables."""
    import numpy as np
    from Bio.PDB import PDBParser
    from Bio.PDB.Polypeptide import is_aa
    from rdkit import Chem
    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    protein = torch.load(protein_pt, map_location="cpu", weights_only=True)
    ligand = torch.load(ligand_pt, map_location="cpu", weights_only=True)
    if ligand.get("profile_source") == "smiles":
        raise ValueError("Bound coordinate alignment requires a bound-SDF profile")
    chains = protein["chains"]
    order = protein.get("chain_order", list(chains))
    parsed = {c: (v["sequence"], v["foldseek_sequence"], v["combined_sequence"])
              for c, v in chains.items()}
    embeddings = {c: v["embeddings"] for c, v in chains.items()}
    table = build_residue_table(protein["protein_path"], parsed, embeddings, order)
    mol, world = load_ligand_geometry(ligand)
    source_sdf = Path(ligand["source_sdf"])
    if hashlib.sha256(source_sdf.read_bytes()).hexdigest() != ligand["source_sha256"]:
        raise ValueError("The original SDF changed after profile extraction")
    supplier = Chem.SDMolSupplier(str(source_sdf), removeHs=False)
    if len(supplier) != 1 or supplier[0] is None:
        raise ValueError("Expected one valid source ligand")
    source_mol = supplier[0]
    n = source_mol.GetNumAtoms()
    if n != ligand["source_atom_count"] or mol.GetNumAtoms() < n:
        raise ValueError("Saved source atom count does not match original SDF")
    if any(source_mol.GetAtomWithIdx(i).GetAtomicNum() != mol.GetAtomWithIdx(i).GetAtomicNum()
           for i in range(n)):
        raise ValueError("Original SDF and profile atom ordering differ")
    np.testing.assert_allclose(source_mol.GetConformer().GetPositions(),
                               world["atom_positions"][:n], atol=1e-3, rtol=0)
    features, settings = recover_pharmacophore_membership(mol, ligand)
    atom_table, analyzed_pdb = map_plip_ligand_atoms(
        report_xml, ligand_id, mol, world["atom_positions"],
    )
    if (atom_table.profile_atom_index >= n).any():
        raise ValueError("A profile heavy atom is absent from the original SDF")
    atom_table["source_sdf_atom_index"] = atom_table.profile_atom_index
    # Confirm that PLIP's structure and SaProt's source retain the same residue IDs/pose.
    analyzed = PDBParser(QUIET=True).get_structure("plip", analyzed_pdb)[0]
    ca_positions = {}
    for chain in analyzed:
        for residue in chain:
            if "CA" in residue and is_aa(residue, standard=False):
                key = (chain.id, residue.id[1], residue.id[2].strip(), residue.get_resname().strip())
                if key in ca_positions:
                    raise ValueError("Ambiguous residue identity in PLIP structure")
                ca_positions[key] = residue["CA"].coord
    for row in table.itertuples():
        key = (row.chain_id, row.residue_number, row.insertion_code, row.residue_name)
        if key not in ca_positions or not np.allclose(
            ca_positions[key], [row.x, row.y, row.z], atol=0.02, rtol=0,
        ):
            raise ValueError(f"Protein residue identity or coordinates changed in PLIP: {key}")
    atom_to_plip = dict(zip(atom_table.profile_atom_index, atom_table.plip_atom_id))
    for feature in features:
        feature["plip_heavy_atom_ids"] = sorted(
            int(atom_to_plip[i]) for i in feature["profile_atom_indices"]
            if i in atom_to_plip
        )
    table.to_csv(output_dir / "protein_residues.csv", index=False)
    atom_table.to_csv(output_dir / "ligand_atom_mapping.csv", index=False)
    (output_dir / "pharmacophore_mapping.json").write_text(
        json.dumps({"settings": settings, "features": features}, indent=2), encoding="utf-8",
    )
    torch.save({
        "protein_positions": torch.tensor(table[["x", "y", "z"]].values, dtype=torch.float32),
        "ligand_atom_positions": torch.tensor(world["atom_positions"], dtype=torch.float32),
        "ligand_pharm_positions": torch.tensor(world["pharm_positions"], dtype=torch.float32),
        "ligand_pharm_directions": torch.tensor(world["pharm_directions"], dtype=torch.float32),
        "ligand_surface": None if "surface" not in world else torch.tensor(world["surface"], dtype=torch.float32),
        "chain_order": order,
        "protein_pt": str(protein_pt), "ligand_pt": str(ligand_pt),
        "report_xml": str(report_xml), "analyzed_pdb": analyzed_pdb,
        "ligand_id": ligand_id,
    }, output_dir / "aligned_coordinates.pt")
    print(f"Aligned {len(table)} residues, {len(atom_table)} heavy atoms, {len(features)} pharmacophores")
    print(f"Saved to {output_dir}")
    return table, atom_table, features


# Optional command-line entry points. Notebooks can import the functions above.

def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    ligand = commands.add_parser("map-ligand", help="Map PLIP contacts to v2 pharmacophores")
    ligand.add_argument("--config", default="configs/config.yaml")
    ligand.add_argument("--complex-id", required=True)
    ligand.add_argument("--ligand-id", help="PLIP site in HETID:CHAIN:POSITION format")
    ligand.add_argument("--report-xml", help="Override the report found in plip_summary.tsv")

    legacy = commands.add_parser("align-bound", help="Export the legacy bound-frame alignment")
    legacy.add_argument("--protein-pt", required=True)
    legacy.add_argument("--ligand-pt", required=True)
    legacy.add_argument("--report-xml", required=True)
    legacy.add_argument("--ligand-id", required=True)
    legacy.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    if args.command == "align-bound":
        align_inputs(args.protein_pt, args.ligand_pt, args.report_xml, args.ligand_id, args.output_dir)
        return

    cfg = load_config(project_path(args.config))
    data_dir = project_path(cfg["data"])
    cid = args.complex_id
    if not cid or cid in {".", ".."} or any(char in cid for char in "/\\"):
        parser.error("--complex-id must be a single complex name")

    v2_dir = project_path(cfg.get("shepherd", {}).get("smiles_output", data_dir / "shepherd_embeddings_v2"))
    report = project_path(args.report_xml or successful_report(data_dir, cid))
    result = build_mapping(
        data_dir / cid / f"{cid}_ligand.sdf",
        v2_dir / cid / f"{cid}_ligand.pt",
        report, args.ligand_id, complex_id=cid,
    )

    # Write the complete audit report before replacing an earlier result.
    output = data_dir / "ligand_feature_mappings"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{cid}.json"
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(result, handle, indent=2)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    mapped = sum(contact["status"] == "mapped" for contact in result["contacts"])
    print(f"{cid}: mapped {mapped}/{len(result['contacts'])} supported contacts to v2 features")
    print(f"Saved {path}")


def format_loss(metrics, site_weight):
    result = f"loss {metrics['total']:.4f} | pair BCE {metrics['pair']:.4f}"
    if site_weight > 0:
        result += f" | site focal {metrics['site']:.4f}"
    if "alignment" in metrics:
        result += f" | alignment margin loss {metrics['alignment']:.4f}"
    return result


def format_metrics(metrics, site_weight):
    """Report separate pair and site metrics so either task can be diagnosed."""
    result = format_loss(metrics, site_weight)
    result += f" | pair micro BCE {metrics['pair_micro_bce']:.4f}"
    if site_weight > 0:
        result += f" | site BCE {metrics['site_bce']:.4f}"
    for task in ("pair", "site"):
        if f"{task}_precision" not in metrics:
            continue
        precision = metrics[f"{task}_precision"]
        recall = metrics[f"{task}_recall"]
        auprc = metrics[f"{task}_auprc"]
        auroc = metrics[f"{task}_auroc"]
        p = f"{precision:.1%}" if precision is not None else "n/a"
        r = f"{recall:.1%}" if recall is not None else "n/a"
        ap = f"{auprc:.4f}" if auprc is not None else "n/a"
        roc = f"{auroc:.4f}" if auroc is not None else "n/a"
        result += f" | {task} AUPRC/AUROC {ap}/{roc} P/R {p}/{r}"
    if "alignment" in metrics:
        def formatted(key):
            value = metrics.get(key)
            return f"{value:.4f}" if value is not None else "n/a"

        result += (
            f" | aligned macro AUPRC/AUROC {formatted('alignment_macro_auprc')}/"
            f"{formatted('alignment_macro_auroc')}"
            f" | raw cosine macro AUPRC/AUROC {formatted('raw_cosine_macro_auprc')}/"
            f"{formatted('raw_cosine_macro_auroc')}"
            f" | alignment anchors R/P {metrics['alignment_residue_anchors']}/"
            f"{metrics['alignment_pharmacophore_anchors']}"
            f" | added outside-pocket negatives {metrics.get('alignment_outside_negatives', 0)}"
        )
    return result

"""Keep console reporting short; full diagnostics remain in CSV and JSON."""

def compact_metrics(metrics):
    def val(key):
        x = metrics.get(key)
        return "n/a" if x is None else f"{x:.4f}"

    lines = [f"loss {val('total')} | pharm focal {val('pharm_site')}"]
    if "pharm_retrieval_full_mrr" in metrics:
        prefix = "pharm_retrieval_full_"
        lines.append("primary | " + " | ".join(
            f"{title} {val(prefix+key)}" for key, title in (
                ("recall5", "R@5"), ("mrr", "MRR"), ("hits1", "Hits@1"),
                ("macro_ap", "query AP"),
            )))
    lines.append("secondary | " + " | ".join(
        f"{title} {val(key)}" for key, title in (
            ("pharm_site_auprc", "pharm AP"), ("site_auprc", "site AP"),
            ("site_auroc", "site AUROC"), ("pair_auprc", "pair AP"),
            ("pair_auroc", "pair AUROC"),
        )))
    if "shared_cosine_auprc" in metrics:
        lines.append("shared space | AP " + val("shared_cosine_auprc")
                     + " | MRR " + val("pharm_retrieval_shared_full_mrr"))
    if "alignment_macro_auprc" in metrics:
        lines.append(f"alignment macro AP {val('alignment_macro_auprc')}")
    return " | ".join(lines)



if __name__ == "__main__":
    main()