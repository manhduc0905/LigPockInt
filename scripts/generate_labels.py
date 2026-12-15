"""Generate complete V5 labels from existing PLIP reports and input caches."""

import argparse
import csv
import hashlib
import logging
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from utils.utils import (
    ligand_sites, load_ligand_geometry, map_plip_ligand_atoms,
    recover_pharmacophore_membership,
)
from utils.interaction_vocab import (
    FEATURE_FOR_INTERACTION, INTERACTION_TYPES, validate_interaction_types,
)

LABEL_POLICY = "dense_observed_plip_v3_fixed"
ORIENTATION_POLICY = "backbone_local_approach_v5"
logger = logging.getLogger(__name__)



# PLIP mapping and supervision


TAGS = {
    "hydrogen_bond": "HBOND",
    "hydrophobic_interaction": "HYDROPHOBIC",
    "salt_bridge": "SALT_BRIDGE",
    "pi_stack": "PI_STACK",
    "pi_cation_interaction": "PI_CATION",
    "halogen_bond": "HALOGEN_BOND",
    "water_bridge": "WATER_BRIDGE",
}


def selected_site(root, ligand_id):
    sites = [s for s in root.findall("bindingsite") if ":".join(
        s.findtext(f"identifiers/{f}", "").strip()
        for f in ("hetid", "chain", "position")) == ligand_id]
    if len(sites) != 1:
        raise ValueError(f"Expected exactly one selected PLIP site: {ligand_id}")
    return sites[0]


def _residue(e):
    return (e.findtext("reschain", "").strip(), int(e.findtext("resnr")),
            e.findtext("restype", "").strip().upper())


def _atom(e, *names):
    for name in names:
        value = e.findtext(name)
        if value is not None and value.strip():
            result = int(value)
            if result > 0:
                return result
    raise ValueError(f"Missing/invalid atom index {names}")


def _bool(e, name):
    value = e.findtext(name, "").strip().lower()
    if value in ("true", "1"):
        return True
    if value in ("false", "0"):
        return False
    raise ValueError(f"Missing/invalid Boolean {name}: {value!r}")


def _ligand_group(e):
    children = e.findall("lig_idx_list/idx")
    if children:
        values = tuple(sorted({int(x.text) for x in children}))
        if not values or min(values) <= 0:
            raise ValueError("Invalid ligand atom group")
        return values
    text = e.findtext("lig_idx_list", "").strip()
    if not text:
        raise ValueError("Missing ligand atom group")
    values = tuple(sorted({int(x) for x in re.split(r"[,\s]+", text)}))
    if not values or min(values) <= 0:
        raise ValueError("Invalid ligand atom group")
    return values


def _center(e, name):
    item = e.find(name)
    if item is None:
        return None
    try:
        return tuple(float(item.findtext(a)) for a in ("x", "y", "z"))
    except (ValueError, TypeError):
        return None


def parse_contact(e):
    """Extract ligand/protein endpoints without confusing their roles."""
    kind = TAGS[e.tag]
    contact = {"residue": _residue(e), "interaction": kind,
               "ligand_atoms": (), "protein_atoms": (), "feature_type": None,
               "protein_center": _center(e, "protcoo"), "source_id": e.get("id"),
               "status": "unmapped"}
    try:
        if kind in ("HBOND", "WATER_BRIDGE"):
            donor = _atom(e, "donoridx", "donor_idx")
            acceptor = _atom(e, "acceptoridx", "acceptor_idx")
            protein_donor = _bool(e, "protisdon")
            contact["ligand_atoms"] = (acceptor if protein_donor else donor,)
            contact["protein_atoms"] = (donor if protein_donor else acceptor,)
            contact["feature_type"] = "Acceptor" if protein_donor else "Donor"
            if kind == "WATER_BRIDGE":
                contact["water_idx"] = _atom(e, "water_idx", "wateridx")
        elif kind == "HYDROPHOBIC":
            contact.update(ligand_atoms=(_atom(e, "ligcarbonidx"),),
                           protein_atoms=(_atom(e, "protcarbonidx"),),
                           feature_type="Hydrophobe")
        elif kind in ("SALT_BRIDGE", "PI_STACK", "PI_CATION"):
            # Group XML records do not generally contain protein atom IDs.
            # Protein identity is checked against the reported group center.
            contact["ligand_atoms"] = _ligand_group(e)
            contact["feature_type"] = (
                "Anion" if _bool(e, "protispos") else "Cation"
            ) if kind == "SALT_BRIDGE" else (
                "Aromatic" if kind == "PI_STACK" or _bool(e, "protcharged") else "Cation"
            )
        elif kind == "HALOGEN_BOND":
            # PLIP's ligand is the halogen donor. Use atom IDs, not
            # ligcoo/protcoo: some PLIP versions exchange these coordinates.
            contact.update(ligand_atoms=(_atom(e, "don_idx", "donidx"),),
                           protein_atoms=(_atom(e, "acc_idx", "accidx"),),
                           feature_type="Halogen")
    except (ValueError, TypeError) as exc:
        contact.update(status="malformed_contact", parse_error=str(exc))
    return contact


def parse_report(report_xml, ligand_id):
    """Collect seven types and deferred metal groups from THE target site."""
    root = ET.parse(report_xml).getroot()
    container = selected_site(root, ligand_id).find("interactions")
    if container is None:
        raise ValueError("Selected binding site has no interactions section")
    contacts, metals, skipped = [], [], set()
    for group in container:
        for e in group:
            if e.tag in TAGS:
                contacts.append(parse_contact(e))
            elif e.tag == "metal_complex":
                metals.append(e)
            else:
                # Unknown contact types must never be silently treated as absent.
                skipped.add(e.tag)
                contacts.append({"residue": _residue(e), "interaction": None,
                                 "status": "unsupported_type", "feature_type": None,
                                 "protein_atoms": (), "ligand_atoms": (),
                                 "protein_center": _center(e, "protcoo")})
    return contacts, metals, sorted(skipped)


def deferred_metal_contacts(records, plip_to_bound):
    """Only mask protein endpoints of a metal shared with the target ligand.

    Do NOT create metal positives or block unrelated Zn/cofactor sites.
    Ligand metal atoms themselves can also coordinate a protein target.
    """
    groups = defaultdict(list)
    for e in records:
        try:
            idx = _atom(e, "metal_idx")
            groups[(idx, e.findtext("complexnum", "").strip())].append(e)
        except (ValueError, TypeError):
            # Cannot establish a shared metal. Preserve uncertainty rather
            # than infer its protein endpoint from another metal's record.
            if e.findtext("location", "").startswith("protein"):
                yield {"residue": _residue(e), "interaction": None,
                       "status": "deferred_metal", "feature_type": None,
                       "protein_atoms": (), "ligand_atoms": (),
                       "protein_center": _center(e, "targetcoo")}
    for (metal_idx, _), group in groups.items():
        target_participates = metal_idx in plip_to_bound
        for e in group:
            if e.findtext("location", "").strip().lower() == "ligand":
                try:
                    # A target marked ligand in the selected site may be
                    # unmapped. Mask its shared protein partner rather than
                    # silently call it negative; never emit a positive.
                    _atom(e, "target_idx")
                    target_participates = True
                except (TypeError, ValueError):
                    target_participates = True  # malformed target endpoint
        if not target_participates:
            continue
        for e in group:
            if e.findtext("location", "").strip().lower().startswith("protein"):
                try:
                    atoms = (_atom(e, "target_idx"),)
                except (TypeError, ValueError):
                    atoms = ()
                yield {"residue": _residue(e), "interaction": None,
                       "status": "deferred_metal", "feature_type": None,
                       "protein_atoms": atoms, "ligand_atoms": (),
                       "protein_center": _center(e, "targetcoo")}


def graph_mappings(bound, unposed, cap=4096):
    """Map original heavy-atom indices via exact chemical graph isomorphisms.

    Use every symmetry-compatible match; never silently select the first.
    Explicit hydrogens may differ between files. Chemistry/stereochemistry
    mismatch or a truncated match list produces unknown supervision.
    """
    from rdkit import Chem

    def heavy(mol):
        mol = Chem.Mol(mol)
        for a in mol.GetAtoms():
            a.SetIntProp("_label_original_idx", a.GetIdx())
        mol = Chem.RemoveHs(mol)
        if any(a.GetAtomicNum() <= 1 for a in mol.GetAtoms()):
            raise ValueError("Cannot remove all hydrogen atoms for graph mapping")
        ids = [a.GetIntProp("_label_original_idx") for a in mol.GetAtoms()]
        return mol, ids

    b, bi = heavy(bound)
    u, ui = heavy(unposed)
    if b.GetNumAtoms() != u.GetNumAtoms() or b.GetNumBonds() != u.GetNumBonds():
        return []
    matches = u.GetSubstructMatches(b, uniquify=False, useChirality=True, maxMatches=cap+1)
    if len(matches) > cap:
        return []
    # Guard exact atom/bond chemistry, beyond substructure matching alone.
    def signature(a):
        return (a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope(),
                a.GetIsAromatic())
    maps = []
    for match in matches:
        if any(signature(b.GetAtomWithIdx(i)) != signature(u.GetAtomWithIdx(j))
               for i, j in enumerate(match)):
            continue
        if any(u.GetBondBetweenAtoms(match[x.GetBeginAtomIdx()], match[x.GetEndAtomIdx()]).GetBondType()
               != x.GetBondType() for x in b.GetBonds()):
            continue
        maps.append({bi[i]: ui[j] for i, j in enumerate(match)})
    return maps


def map_feature(contact, plip_to_bound, maps, features):
    """A positive requires a unique feature across ALL plausible atom maps.

    Atom endpoints use membership; rings use exact atom-set equality; charged
    groups use exact equality first, then full containment (never one-atom
    overlap). If uncertain, return plausible candidates for masking.
    """
    if contact["status"] in ("malformed_contact", "unsupported_type", "deferred_metal"):
        return contact
    role = contact["feature_type"]
    candidates = [(f["feature_row"], set(f["profile_atom_indices"]))
                  for f in features if f["type_name"] == role]
    contact["candidate_pharms"] = [p for p, _ in candidates]
    ids = contact["ligand_atoms"]
    if not ids or not maps or any(a not in plip_to_bound for a in ids):
        contact["status"] = "unresolved_ligand_atoms"
        return contact
    bound_ids = [plip_to_bound[a] for a in ids]
    outcomes = []
    for mapping in maps:
        if any(a not in mapping for a in bound_ids):
            contact["status"] = "unresolved_ligand_atoms"
            return contact
        atoms = {mapping[a] for a in bound_ids}
        exact = {p for p, members in candidates if atoms == members}
        if role == "Aromatic":
            hits = exact
        elif role in ("Anion", "Cation"):
            hits = exact or {p for p, members in candidates if atoms <= members}
        else:
            hits = {p for p, members in candidates if atoms <= members}
        outcomes.append(hits)
    possible = set().union(*outcomes)
    if len(possible) == 1 and all(hit == possible for hit in outcomes):
        contact.update(status="mapped", pharm_index=next(iter(possible)),
                       candidate_pharms=sorted(possible))
    elif possible:
        # A mapping with no match means the fallback role mask is safer.
        if all(outcomes):
            contact["candidate_pharms"] = sorted(possible)
        contact["status"] = "ambiguous_feature"
    else:
        contact["status"] = "no_compatible_feature"
    return contact


def water_available(pdb_path):
    """Water-negative labels are conditional on water being in the PLIP input."""
    with open(pdb_path, encoding="utf-8", errors="replace") as handle:
        return any(line.startswith(("ATOM  ", "HETATM")) and
                   line[17:20].strip() in {"HOH", "WAT", "DOD", "H2O"}
                   for line in handle)


def dense_labels(residue_keys, source_groups, feature_types, contacts, rows,
                 *, interaction_types=INTERACTION_TYPES, unavailable=()):
    kinds = validate_interaction_types(interaction_types)
    R, P, K = len(residue_keys), len(feature_types), len(kinds)
    if not R or not P or len(contacts) != len(rows):
        raise ValueError("Expected nonempty residue/feature axes and aligned contacts")
    compatible = np.array([[f in FEATURE_FOR_INTERACTION[k] for k in kinds]
                           for f in feature_types], dtype=bool)
    assessable = compatible & np.array([k not in unavailable for k in kinds])
    targets = np.zeros((R, P, K), dtype=np.float32)
    valid = np.broadcast_to(assessable[None], targets.shape).copy()
    site = np.zeros(R, dtype=np.float32)
    site_valid = np.ones(R, dtype=bool)
    # Track unresolved interactions separately from structurally unassessed
    # channels (e.g. water absent). Only the former mask individual [R,P].
    pharm_unknown = np.zeros((R, P), dtype=bool)
    by_key = {}
    for r, key in enumerate(residue_keys):
        by_key.setdefault(key, []).append(r)
    for c, row in zip(contacts, rows):
        kind = c.get("interaction")
        k = kinds.index(kind) if kind in kinds else None
        key = tuple(c["residue"])
        if row is not None:
            affected = [row]
        elif key in by_key:
            affected = by_key[key]
        elif key in source_groups:
            # The residue exists but was not represented by SaProt.
            continue
        elif key[2] in {"HOH", "WAT", "DOD", "H2O"}:
            continue
        elif c.get("status") == "deferred_metal":
            # An unrelated/non-protein metal record never wipes the complex.
            continue
        else:
            # A genuine reported receptor endpoint is not resolvable.
            # Mask this family, not unrelated typed families.
            affected = list(range(R))

        if k is None:
            # A deferred/unsupported family is not a positive in this model.
            # Keep site and untyped negatives unknown where it may occur.
            site_valid[affected] = False
            if c.get("status") == "deferred_metal":
                ps = [p for p, f in enumerate(feature_types)
                      if f in {"ZnBinder", "Acceptor", "Anion"}]
            elif kind in FEATURE_FOR_INTERACTION:
                ps = [p for p, f in enumerate(feature_types) if f in FEATURE_FOR_INTERACTION[kind]]
            else:
                ps = list(range(P))
            pharm_unknown[np.ix_(affected, ps)] = True
            continue

        if row is not None:
            # Site positives survive missing/ambiguous ligand feature mapping.
            site[row] = 1
        else:
            site_valid[affected] = False

        if c.get("status") == "mapped" and row is not None:
            p = c["pharm_index"]
            if not compatible[p, k]:
                raise ValueError(f"Incompatible positive: {kind}, {feature_types[p]}")
            targets[row, p, k] = 1
            continue

        # Mask only plausible feature candidates, of this interaction family.
        # If the ligand endpoint mapped but the residue did not, protect that
        # feature across all plausible residue rows.
        ps = c.get("candidate_pharms")
        if ps is None or not ps:
            role = c.get("feature_type")
            ps = [p for p, f in enumerate(feature_types)
                  if compatible[p, k] and (role is None or f == role)]
        valid[np.ix_(affected, ps, [k])] = False
        pharm_unknown[np.ix_(affected, ps)] = True

    # Positives always override masks, including missing-water flags.
    valid |= targets.astype(bool)
    site_valid |= site.astype(bool)
    pharm = targets.any(axis=-1).astype(np.float32)
    # Dense negatives for assessable feature families, except those implicated
    # in an unresolved contact. ZnBinder-only tokens are unsupervised.
    pharm_valid = ((assessable.any(axis=-1)[None, :] & ~pharm_unknown)
                   | pharm.astype(bool))
    return dict(targets=targets, valid=valid, site_targets=site,
                site_valid=site_valid, pharm_targets=pharm, pharm_valid=pharm_valid)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    """Hash large input caches without loading the entire file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_reports(data_dir):
    """Read the exact reports selected by the reproducible PLIP batch."""
    reports = defaultdict(list)
    with (data_dir / "plip_summary.tsv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["status"] in {"completed", "reused"} and row["report_xml"]:
                reports[row["complex_id"].strip()].append(row["report_xml"])
    return reports


def select_ligand(report_xml, requested=None):
    """Prefer the ligand assigned by the complex assembly script."""
    sites = ligand_sites(report_xml)
    if requested is None:
        if "LIG:Z:1" in sites:
            requested = "LIG:Z:1"
        else:
            assembled = [site for site in sites if site.startswith("LIG:") and site.endswith(":1")]
            if len(assembled) == 1:
                requested = assembled[0]
            # Do not silently select a lone metal/cofactor binding site.
            # Other ligand names can be selected explicitly by --ligand-id.
    if requested is None or sites.count(requested) != 1:
        raise ValueError(f"Cannot select one ligand. Use --ligand-id. Report sites: {sites}")
    return requested


def map_ligand(sdf_path, profile, report_xml, ligand_id):
    """Transfer PLIP ligand atom IDs to the saved pharmacophore memberships."""
    from rdkit import Chem

    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
    if len(supplier) != 1 or supplier[0] is None or not supplier[0].GetNumConformers():
        raise ValueError(f"Expected one valid bound conformer: {sdf_path}")

    bound = supplier[0]
    xyz = bound.GetConformer().GetPositions()
    if not np.isfinite(xyz).all():
        raise ValueError(f"Nonfinite bound ligand coordinates: {sdf_path}")

    unposed, _ = load_ligand_geometry(profile)
    features, _ = recover_pharmacophore_membership(unposed, profile)
    # Strict heavy-atom graph mapping preserves atom identity without
    # using the independently generated conformer's coordinates.
    atom_maps = graph_mappings(bound, unposed)
    if not atom_maps:
        # A different ligand graph must never be used as dense supervision.
        # Diagnose protonation/stereochemistry or highly symmetric ligands.
        raise ValueError("No complete exact heavy-atom graph correspondence (or symmetry cap exceeded)")
    table, analyzed_pdb = map_plip_ligand_atoms(report_xml, ligand_id, bound, xyz)
    plip_to_bound = {int(row.plip_atom_id): int(row.profile_atom_index)
                    for row in table.itertuples()}
    if len(plip_to_bound) != len(table):
        raise ValueError("Duplicate PLIP ligand atom IDs")

    contacts, metals, skipped = parse_report(report_xml, ligand_id)
    contacts = [map_feature(c, plip_to_bound, atom_maps, features) for c in contacts]
    contacts.extend(deferred_metal_contacts(metals, plip_to_bound))
    if metals:
        skipped.append("metal_complex")
    return contacts, features, Path(analyzed_pdb), sorted(set(skipped)), bound, unposed, atom_maps


def residue_key(residue):
    """Use complete PDB residue identity, including insertion and hetero flags."""
    return (
        residue["chain_id"].strip(),
        residue["hetero_flag"].strip(),
        int(residue["residue_number"]),
        residue["insertion_code"].strip(),
        residue["residue_name"].strip().upper(),
    )


def report_key(key):
    """PLIP's chain/number/name triple omits insertion and hetero flags."""
    return key[0], key[2], key[4]


def contact_key(contact):
    chain, number, name = contact["residue"]
    return chain.strip(), int(number), name.strip().upper()


def flattened_residues(protein):
    """Use precisely the same chain order as the training dataloader."""
    chains = protein["chains"]
    order = list(protein["chain_order"])
    if not order or len(order) != len(chains) or set(order) != set(chains):
        raise ValueError("Invalid SaProt chain order")

    residue_ids = []
    for chain_id in order:
        chain = chains[chain_id]
        ids = chain["residue_ids"]
        if len(ids) != len(chain["embeddings"]) or len(ids) != len(chain["sequence"]):
            raise ValueError(f"Chain {chain_id!r} has misaligned residues and embeddings")
        if any(residue["chain_id"] != chain_id for residue in ids):
            raise ValueError(f"Residue identities disagree with chain {chain_id!r}")
        residue_ids.extend(ids)

    keys = [residue_key(residue) for residue in residue_ids]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Expected unique, nonempty cached residue identities")
    return residue_ids


def read_residue_atoms(pdb_path):
    """Index heavy atom coordinates by complete residue identity.

    Keep alternate atom locations and modified residues. Waters are retained
    in the index so the pocket mapping can explicitly ignore them.
    """
    from Bio.PDB import PDBParser

    structure = PDBParser(QUIET=True).get_structure("structure", str(pdb_path))
    if len(structure) != 1:
        raise ValueError(f"Expected a single PDB model: {pdb_path}")

    residues = {}
    for chain in next(structure.get_models()):
        for residue in chain.get_unpacked_list():
            hetero, number, insertion = residue.id
            key = (
                chain.id.strip(), hetero.strip(), int(number),
                insertion.strip(), residue.get_resname().strip().upper(),
            )
            atoms = [
                (atom.get_name().strip(), atom.coord)
                for atom in residue.get_unpacked_list()
                if atom.element.upper() not in {"H", "D"}
            ]
            if key in residues:
                raise ValueError(f"Duplicate source residue identity: {key}")
            residues[key] = atoms
    return residues


def map_protein_rows(report_xml, analyzed_pdb, source_residues, residue_ids, contacts):
    """Resolve each PLIP protein endpoint using its atom coordinates."""
    from plip.basic import config
    from plip.structure.preparation import PDBComplex

    row_by_id = {residue_key(residue): row for row, residue in enumerate(residue_ids)}
    candidates = defaultdict(list)
    for key, atoms in source_residues.items():
        candidates[report_key(key)].extend((key, xyz) for _, xyz in atoms)

    # Reproduce the original PLIP atom numbering on its analyzed PDB.
    needed = {atom_id for contact in contacts for atom_id in contact["protein_atoms"]}
    coords = {}
    previous = config.NOHYDRO, config.NOFIX, config.MODEL
    try:
        config.NOHYDRO = True
        config.NOFIX = False
        config.MODEL = int(ET.parse(report_xml).getroot().findtext("model", "1"))
        complex_ = PDBComplex()
        complex_.output_path = str(Path(report_xml).parent)
        complex_.load_pdb(str(analyzed_pdb))
        for atom in complex_.protcomplex:
            if atom.atomicnum <= 1:
                continue
            atom_id = complex_.Mapper.mapid(atom.idx, mtype="protein")
            if atom_id is None:
                continue
            atom_id = int(atom_id)
            if atom_id in needed:
                if atom_id in coords:
                    raise ValueError(f"Duplicate PLIP atom ID: {atom_id}")
                coords[atom_id] = np.asarray(atom.coords, dtype=float)
    finally:
        config.NOHYDRO, config.NOFIX, config.MODEL = previous

    protein_rows = []
    for contact in contacts:
        possible = candidates[contact_key(contact)]
        atom_ids = contact["protein_atoms"]
        if atom_ids:
            matched = set()
            for atom_id in atom_ids:
                if atom_id not in coords:
                    break
                keys = {key for key, xyz in possible
                        if np.linalg.norm(xyz - coords[atom_id]) <= 0.02}
                if len(keys) != 1:
                    break
                matched.update(keys)
            else:
                if len(matched) == 1:
                    protein_rows.append(row_by_id.get(next(iter(matched))))
                    continue
        else:
            # The standard XML for salt/π contacts provides a protein group
            # centroid, not an atom-index list. A unique complete residue
            # identity whose heavy-atom bounds contain that centroid is
            # sufficient; ambiguous insertion codes remain unresolved.
            center = contact.get("protein_center")
            keys = {key for key, _ in possible}
            if center is not None and np.isfinite(center).all() and len(keys) == 1:
                key = next(iter(keys))
                xyz = np.asarray([v for k, v in possible if k == key])
                if ((np.asarray(center) >= xyz.min(axis=0)-0.05).all()
                    and (np.asarray(center) <= xyz.max(axis=0)+0.05).all()):
                    protein_rows.append(row_by_id.get(key))
                    continue
        protein_rows.append(None)
    return protein_rows


def find_pocket_rows(pocket_path, source_residues, residue_ids):
    """Map PDBbind's observed pocket to cached SaProt row indices.

    A residue must match the full PDB identity and have a matching named heavy
    atom coordinate. Water and unrelated non-protein records cannot become
    residue labels. An unmatched protein-like pocket record makes the pocket
    unreliable for negative supervision, so fail the complex explicitly.
    """
    from Bio.PDB.Polypeptide import is_aa

    cached = {residue_key(residue): i for i, residue in enumerate(residue_ids)}
    missing = set(cached) - set(source_residues)
    if missing:
        raise ValueError(f"Cached residues absent from the source PDB: {sorted(missing)[:3]}")

    cached_groups = {report_key(key) for key in cached}
    pocket = read_residue_atoms(pocket_path)
    rows = set()
    for key, atoms in pocket.items():
        if key[1] == "W" or key[4] in {"HOH", "WAT", "DOD"}:
            continue
        if key not in source_residues:
            names = {name for name, _ in atoms}
            protein_like = (
                key[1] == ""
                or is_aa(key[4], standard=False)
                or {"N", "CA", "C"} <= names
                or key[4] in {"UNK", "PCA", "DAL"}
                or report_key(key) in cached_groups
            )
            if protein_like:
                raise ValueError(f"Pocket protein residue absent from source PDB: {key}")
            continue

        if key not in cached:
            # E.g. a residue omitted by Foldseek or a non-protein cofactor.
            continue

        if not any(
            name == original_name and np.linalg.norm(xyz - original_xyz) <= 0.02
            for name, xyz in atoms
            for original_name, original_xyz in source_residues[key]
        ):
            raise ValueError(f"Pocket/source coordinates disagree for residue {key}")
        rows.add(cached[key])

    if not rows:
        raise ValueError(f"No cached protein residues matched the pocket: {pocket_path}")
    return rows


def build_v5(cid, data_dir, protein_pt, ligand_pt, report_xml, ligand_id, interaction_types=INTERACTION_TYPES):
    """Create aligned pair and site tensors with reproducible source hashes."""
    import torch

    pdb_path = data_dir / cid / f"{cid}_protein.pdb"
    sdf_path = data_dir / cid / f"{cid}_ligand.sdf"
    pocket_path = data_dir / cid / f"{cid}_pocket.pdb"

    protein_bytes = protein_pt.read_bytes()
    ligand_bytes = ligand_pt.read_bytes()
    source_pdb_hash = sha256(pdb_path.read_bytes())
    pocket_hash = sha256(pocket_path.read_bytes())
    report_hash = sha256(report_xml.read_bytes())
    sdf_hash = sha256(sdf_path.read_bytes())

    protein = torch.load(BytesIO(protein_bytes), map_location="cpu", weights_only=False)
    ligand = torch.load(BytesIO(ligand_bytes), map_location="cpu", weights_only=False)
    if ligand.get("profile_source") != "smiles":
        raise ValueError("Expected a SMILES-derived ShEPhERD profile")
    if "protein_sha256" in protein and source_pdb_hash != protein["protein_sha256"]:
        raise ValueError("Source PDB changed since SaProt extraction")

    residue_ids = flattened_residues(protein)
    source_residues = read_residue_atoms(pdb_path)
    pocket_rows = find_pocket_rows(pocket_path, source_residues, residue_ids)
    ligand_id = select_ligand(report_xml, ligand_id)
    contacts, features, analyzed_pdb, skipped_types, bound, unposed, atom_maps = map_ligand(
        sdf_path, ligand, report_xml, ligand_id,
    )
    analyzed_hash = sha256(analyzed_pdb.read_bytes())
    n_features = len(ligand["pharm_types"])
    features = sorted(features, key=lambda feature: feature["feature_row"])
    if [feature["feature_row"] for feature in features] != list(range(n_features)):
        raise ValueError("Feature rows differ from the ligand cache")
    if n_features == 0:
        raise ValueError("No pharmacophores")

    protein_rows = map_protein_rows(
        report_xml, analyzed_pdb, source_residues, residue_ids, contacts,
    )
    # Water absence is not proof of no water-mediated interactions.
    # The typed channel is unassessed in that case. The [R,P] task
    # describes the observed interactions from assessable channels.
    unavailable = []
    if not water_available(analyzed_pdb):
        if any(c["interaction"] == "WATER_BRIDGE" for c in contacts):
            raise ValueError("PLIP reports water bridges but analyzed PDB has no water")
        unavailable.append("WATER_BRIDGE")
    unresolved = [
        {**c, "protein_row": r}
        for c, r in zip(contacts, protein_rows)
        if c["status"] != "mapped" or r is None
    ]
    # Recheck provenance; bound coordinates never become model features.
    for path, digest in ((pdb_path, source_pdb_hash), (pocket_path, pocket_hash),
                         (report_xml, report_hash), (sdf_path, sdf_hash),
                         (analyzed_pdb, analyzed_hash)):
        if sha256(path.read_bytes()) != digest:
            raise ValueError(f"Source changed while constructing labels: {path}")

    # Include resolved receptor rows in the audit record, not model inputs.
    for c, row in zip(contacts, protein_rows):
        c["protein_row"] = row
    dense = dense_labels(
        [report_key(residue_key(r)) for r in residue_ids],
        {report_key(key) for key in source_residues},
        [feature["type_name"] for feature in features],
        contacts, protein_rows, interaction_types=interaction_types,
        unavailable=unavailable,
    )
    tensors = {name: torch.from_numpy(value) for name, value in dense.items()}
    counts = summarize_labels(tensors, contacts, unresolved, interaction_types, pocket_rows)

    payload = {
        "complex_id": cid,
        **tensors,
        "format_version": 5,
        "site_label_version": 3,
        "label_policy": LABEL_POLICY,
        # Store pocket rows so resumed caches can recover all manifest counts.
        "pocket_rows": sorted(pocket_rows),
        "unavailable_interaction_types": unavailable,
        "water_available": "WATER_BRIDGE" not in unavailable,
        "contacts": contacts,
        "feature_types": [feature["type_name"] for feature in features],
        "interaction_types": interaction_types,
        "residue_ids": residue_ids,
        "unresolved_contacts": unresolved,
        "skipped_plip_types": skipped_types,
        "source": {
            "protein_cache_sha256": sha256(protein_bytes),
            "ligand_cache_sha256": sha256(ligand_bytes),
            "report_xml_sha256": report_hash,
            "analyzed_pdb_sha256": analyzed_hash,
            # Relative to the report, so copying an entire PLIP directory
            # does not invalidate otherwise identical supervision.
            "analyzed_pdb_relpath": os.path.relpath(
                analyzed_pdb.resolve(), report_xml.parent.resolve()
            ),
            "protein_pdb_sha256": source_pdb_hash,
            "pocket_pdb_sha256": pocket_hash,
            "bound_sdf_sha256": sdf_hash,
            "ligand_id": ligand_id,
        },
    }
    add_geometry(payload, pdb_path, protein, source_residues, bound, unposed, atom_maps, features)
    return payload, counts


def summarize_labels(tensors, contacts, unresolved, interaction_types, pocket_rows):
    """Reconstruct the manifest from actual labels, not stale CSV counts."""
    # Residue rows come from the target tensor, not a variable local
    # to build_labels(). This helper is shared by generation and resume.
    site_targets = tensors["site_targets"]
    counts = {
        "pocket_rows": len(pocket_rows),
        "site_positives_outside_pocket": sum(
            int(site_targets[r]) for r in range(len(site_targets))
            if r not in pocket_rows
        ),
    }
    for name, target, mask in (
        ("site", tensors["site_targets"], tensors["site_valid"]),
        ("pharm", tensors["pharm_targets"], tensors["pharm_valid"]),
    ):
        counts[f"{name}_positives"] = int((mask & (target == 1)).sum())
        counts[f"{name}_negatives"] = int((mask & (target == 0)).sum())
        counts[f"{name}_ignored"] = int((~mask).sum())
    for k, interaction in enumerate(interaction_types):
        target, mask = tensors["targets"][:, :, k], tensors["valid"][:, :, k]
        counts[f"positives_{interaction}"] = int((mask & (target == 1)).sum())
        counts[f"negatives_{interaction}"] = int((mask & (target == 0)).sum())
        counts[f"reported_{interaction}"] = sum(c["interaction"] == interaction for c in contacts)
        counts[f"unresolved_{interaction}"] = sum(row["interaction"] == interaction for row in unresolved)
        counts[f"masked_{interaction}"] = int((~mask).sum())

    return counts


def verify_hash(path, expected):
    """Refuse missing or modified source files."""
    if not isinstance(expected, str) or file_sha256(path) != expected:
        raise ValueError(f"Source changed or provenance missing: {path}")


def validate_cached_tensors(payload, R, P, K):
    """Check every task tensor and cross-task positive consistency."""
    import torch
    for target_name, mask_name, shape in (
        ("targets", "valid", (R, P, K)),
        ("site_targets", "site_valid", (R,)),
        ("pharm_targets", "pharm_valid", (R, P)),
    ):
        targets, valid = payload[target_name], payload[mask_name]
        if not isinstance(targets, torch.Tensor) or not isinstance(valid, torch.Tensor):
            raise ValueError(f"{target_name}/{mask_name}: not tensors")
        if tuple(targets.shape) != shape or tuple(valid.shape) != shape or valid.dtype != torch.bool:
            raise ValueError(f"{target_name}/{mask_name}: invalid shape or mask dtype")
        if not ((targets == 0) | (targets == 1)).all().item():
            raise ValueError(f"{target_name}: nonbinary or nonfinite values")
        if ((targets == 1) & ~valid).any().item():
            raise ValueError(f"{target_name}: positive hidden by mask")

    typed = ((payload["targets"] == 1) & payload["valid"]).any(dim=-1)
    if not torch.equal(typed, payload["pharm_targets"].bool()):
        raise ValueError("Typed and pharmacophore positives disagree")
    if (typed.any(dim=1) & ((payload["site_targets"] != 1) | ~payload["site_valid"])).any().item():
        raise ValueError("Pharmacophore positive missing site positive")
    if not any(payload[m].any().item() for m in ("valid", "site_valid", "pharm_valid")):
        raise ValueError("No valid supervision in cached labels")


def save_labels(payload, path):
    """Publish a complete cache in one atomic rename."""
    import torch

    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_manifest_rows(path):
    """Load previously recorded states, including an interrupted manifest."""
    if not path.exists():
        return {}
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            cid = row.get("complex_id")
            if cid and re.fullmatch(r"[0-9][A-Za-z0-9]{3}", cid):
                # A partially written last line is not proof of completion.
                if not row.get("status"):
                    continue
                rows[cid] = row
    return rows


def replace_manifest(path, fields, rows):
    """Atomically initialize a CSV; never truncate the old file in place."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                            dir=path.parent, prefix=f".{path.stem}.",
                            delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in fields})
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def output_lock(output):
    """Prevent two processes from rewriting the same authoritative manifest.

    A Linux advisory lock is released automatically when a job is killed.
    Different output directories can still be processed independently.
    """
    import fcntl
    with (output / ".generation.lock").open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another label generator is running in {output}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def manifest_fields(interaction_types):
    fields = [
        "complex_id", "status", "label_path", "error", "generation_action", "skipped_plip_types",
        "site_positives", "site_negatives", "site_ignored", "pocket_rows",
        "site_positives_outside_pocket",
        "pharm_positives", "pharm_negatives", "pharm_ignored", "water_available",
    ]
    return fields + [
        f"{name}_{kind}"
        for kind in interaction_types
        for name in ("reported", "positives", "negatives", "masked", "unresolved")
    ]


# Distance and orientation targets


GEOMETRY_POLICY = "min_observed_heavy_atom_distance_v4"


def feature_bound_sets(features, atom_maps, bound_heavy, unposed_heavy):
    """Recover unique bound-heavy-atom sets for every cached feature.

    atom_maps map bound index -> unposed index. A feature is unassessed
    if plausible symmetry mappings disagree on its bound atom membership.
    Explicit hydrogen membership is ignored for heavy-atom distances.
    """
    bound_heavy, unposed_heavy = set(bound_heavy), set(unposed_heavy)
    inverse = [{v: k for k, v in mapping.items()} for mapping in atom_maps]
    result = []
    for feature in features:
        members = set(feature["profile_atom_indices"]) & unposed_heavy
        sets = []
        for mapping in inverse:
            if not members or not members <= mapping.keys():
                break
            atoms = frozenset(mapping[i] for i in members)
            if not atoms <= bound_heavy:
                break
            sets.append(atoms)
        if inverse and len(sets) == len(inverse) and len(set(sets)) == 1:
            result.append(sorted(sets[0]))
        else:
            result.append(None)
    return result


def compute_distances(residue_coordinates, ligand_coordinates, heavy_indices, feature_sets):
    """Return continuous Å targets and independent Boolean geometry masks.

    Invalid targets are zero placeholders, never actual zero distances.
    Missing residue coordinates do not become distant negative examples.
    Distances use all observed heavy atoms, including retained altlocs.
    """
    xyz = np.asarray(ligand_coordinates, dtype=np.float64)
    heavy = np.asarray(sorted(heavy_indices), dtype=np.int64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not heavy.size:
        raise ValueError("Expected bound ligand coordinates and heavy atoms")
    if not np.isfinite(xyz[heavy]).all():
        raise ValueError("Nonfinite bound ligand coordinates")
    R, P = len(residue_coordinates), len(feature_sets)
    site = np.zeros(R, np.float32)
    site_valid = np.zeros(R, bool)
    pharm = np.zeros((R, P), np.float32)
    pharm_valid = np.zeros((R, P), bool)

    # Compute each residue-to-heavy-atom distance once and reuse it for
    # both tasks. No [all protein atoms, all ligand atoms] tensor needed.
    columns = {int(atom): j for j, atom in enumerate(heavy)}
    feature_cols = [
        None if not atoms else np.asarray([columns[i] for i in atoms], dtype=np.int64)
        for atoms in feature_sets
    ]
    for r, atoms in enumerate(residue_coordinates):
        if atoms is None:
            continue
        coords = np.asarray(atoms, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 3 or not len(coords) or not np.isfinite(coords).all():
            continue
        delta = coords[:, None, :] - xyz[heavy][None, :, :]
        nearest = np.sqrt(np.square(delta).sum(axis=-1).min(axis=0))
        site[r], site_valid[r] = nearest.min(), True
        for p, col in enumerate(feature_cols):
            if col is not None:
                pharm[r, p], pharm_valid[r, p] = nearest[col].min(), True
    return dict(site_distances=site, site_dist_valid=site_valid,
                pharm_distances=pharm, pharm_dist_valid=pharm_valid)


def validate_geometry(payload):
    """Check only the additional geometry tensors and numeric invariants."""
    import torch
    R, P = payload["pharm_targets"].shape
    for name, mask, shape in (
        ("site_distances", "site_dist_valid", (R,)),
        ("pharm_distances", "pharm_dist_valid", (R, P)),
    ):
        d, m = payload[name], payload[mask]
        if d.shape != shape or m.shape != shape or m.dtype != torch.bool:
            raise ValueError(f"Invalid geometry tensor: {name}")
        if not torch.isfinite(d).all() or (d < 0).any() or (d[~m] != 0).any():
            raise ValueError(f"Invalid distance values: {name}")
    # The whole ligand contains every pharmacophore's member atoms.
    valid = payload["pharm_dist_valid"]
    if (valid & (~payload["site_dist_valid"][:, None] |
                 (payload["pharm_distances"] + 1e-4 < payload["site_distances"][:, None]))).any():
        raise ValueError("Pharmacophore distances contradict whole-ligand distances")
    if not payload["site_dist_valid"].any():
        raise ValueError("No valid spatial distances")


def unit(v):
    n = np.linalg.norm(v)
    return v / n if np.isfinite(n) and n > 1e-6 else None


def backbone_frames(pdb, residue_ids):
    """N/CA/C frames, columns are orthonormal axes; mask missing/ambiguous residues."""
    from Bio.PDB import PDBParser
    structure = PDBParser(QUIET=True).get_structure("protein", str(pdb))
    if len(structure) != 1:
        raise ValueError("Expected one protein model")
    index = {}
    for chain in next(structure.get_models()):
        for residue in chain.get_unpacked_list():
            h, n, ins = residue.id
            key = (chain.id.strip(), h.strip(), int(n), ins.strip(),
                   residue.get_resname().strip().upper())
            # Select a coherent alternate conformation, never mix A/B atoms.
            atoms = {name: [] for name in ("N", "CA", "C")}
            for atom in residue.get_unpacked_list():
                if atom.name in atoms:
                    atoms[atom.name].append(atom)
            alternatives = {a.altloc.strip() for arr in atoms.values() for a in arr}
            choices = []
            for alt in sorted(alternatives):
                selected = []
                for name in ("N", "CA", "C"):
                    candidates = [a for a in atoms[name] if a.altloc.strip() in ("", alt)]
                    if not candidates:
                        break
                    selected.append(max(candidates, key=lambda a: a.get_occupancy() or 0.0))
                if len(selected) == 3:
                    choices.append((sum(a.get_occupancy() or 0.0 for a in selected),
                                    np.stack([a.coord for a in selected])))
            if choices:
                index[key] = max(choices, key=lambda x: x[0])[1]
    R = len(residue_ids)
    ca = np.zeros((R, 3), np.float32)
    frames = np.zeros((R, 3, 3), np.float32)
    valid = np.zeros(R, bool)
    for i, residue in enumerate(residue_ids):
        xyz = index.get(residue_key(residue))
        if xyz is None or not np.isfinite(xyz).all():
            continue
        n, origin, c = xyz
        x = unit(c - origin)
        if x is None:
            continue
        y = unit(n - origin - np.dot(n - origin, x) * x)
        if y is None:
            continue
        ca[i] = origin
        frames[i] = np.stack((x, y, np.cross(x, y)), axis=-1)
        valid[i] = True
    return ca, frames, valid


def bound_direction(mol, xyz, members, name):
    """Conservative observed axes only. No invented acceptor lone-pair direction."""
    name = str(name).casefold()
    if not members:
        return None, False
    if name == "aromatic" and len(members) >= 3:
        if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in members):
            return None, False
        coords = xyz[members]
        _, s, vh = np.linalg.svd(coords - coords.mean(0), full_matrices=False)
        # Non-collinear, approximately planar aromatic feature.
        if s[1] > 1e-5 and s[2] / s[1] < 0.15:
            return vh[-1], True
    elif name in ("donor", "halogen") and len(members) == 1:
        i = members[0]
        atom = mol.GetAtomWithIdx(i)
        neighbors = list(atom.GetNeighbors())
        if name == "donor":
            # Only the unique explicitly observed donor-H direction.
            hydrogens = [a.GetIdx() for a in neighbors if a.GetAtomicNum() == 1]
            if len(hydrogens) == 1:
                return unit(xyz[hydrogens[0]] - xyz[i]), False
        elif atom.GetAtomicNum() in (9, 17, 35, 53):
            heavy = [a.GetIdx() for a in neighbors if a.GetAtomicNum() > 1]
            if len(heavy) == 1:
                return unit(xyz[i] - xyz[heavy[0]]), False
    return None, False


def orientation_targets(ca, frames, frame_valid, xyz, feature_sets, feature_types, mol):
    R, P = len(ca), len(feature_sets)
    approach = np.zeros((R, P, 3), np.float32)
    direction = np.zeros_like(approach)
    approach_valid = np.zeros((R, P), bool)
    direction_valid = np.zeros_like(approach_valid)
    axial = np.zeros(P, bool)
    for j, members in enumerate(feature_sets):
        if not members or not np.isfinite(xyz[members]).all():
            continue
        center = xyz[members].mean(axis=0)
        delta = center - ca
        norm = np.linalg.norm(delta, axis=-1)
        keep = frame_valid & np.isfinite(norm) & (norm > 1e-6)
        approach[keep, j] = np.einsum("rji,rj->ri", frames[keep],
                                      delta[keep] / norm[keep, None])
        approach_valid[keep, j] = True
        axis, axial[j] = bound_direction(mol, xyz, members, feature_types[j])
        if axis is not None and np.isfinite(axis).all():
            direction[frame_valid, j] = np.einsum("rji,j->ri", frames[frame_valid], axis)
            direction_valid[frame_valid, j] = True
    return dict(pharm_approach=approach, pharm_approach_valid=approach_valid,
                pharm_bound_direction=direction, pharm_bound_direction_valid=direction_valid,
                pharm_bound_direction_axial=axial)


def validate_v5(payload):
    import torch
    validate_geometry(payload)
    R, P = payload["pharm_distances"].shape
    frames, mask = payload["protein_frames"], payload["protein_frame_valid"]
    if frames.shape != (R, 3, 3) or mask.shape != (R,) or mask.dtype != torch.bool:
        raise ValueError("Invalid backbone frames")
    if not torch.isfinite(frames).all() or (frames[~mask] != 0).any():
        raise ValueError("Invalid frame values")
    if mask.any():
        f = frames[mask]
        if not torch.allclose(f.transpose(-1, -2) @ f, torch.eye(3).expand_as(f), atol=1e-5) or (torch.linalg.det(f) < 0.99).any():
            raise ValueError("Frames are not orthonormal")
    for k in ("pharm_approach", "pharm_bound_direction"):
        x, m = payload[k], payload[k + "_valid"]
        if x.shape != (R, P, 3) or m.shape != (R, P) or m.dtype != torch.bool:
            raise ValueError(f"Invalid {k} shape")
        if not torch.isfinite(x).all() or (x[~m] != 0).any():
            raise ValueError(f"Invalid {k}")
        if m.any() and not torch.allclose(x[m].norm(dim=-1), torch.ones_like(x[m].norm(dim=-1)), atol=1e-5):
            raise ValueError(f"Non-unit {k}")
        if (m & (~mask[:, None] | ~payload["pharm_dist_valid"])).any():
            raise ValueError("Orientation with missing frame")
    if payload["pharm_bound_direction_axial"].shape != (P,) or payload["pharm_bound_direction_axial"].dtype != torch.bool:
        raise ValueError("Invalid axial mask")


def add_geometry(payload, pdb, protein, source_residues, bound, unposed, atom_maps, features):
    import torch

    residues = payload["residue_ids"]
    bound_heavy = [atom.GetIdx() for atom in bound.GetAtoms() if atom.GetAtomicNum() > 1]
    unposed_heavy = [atom.GetIdx() for atom in unposed.GetAtoms() if atom.GetAtomicNum() > 1]
    feature_sets = feature_bound_sets(features, atom_maps, bound_heavy, unposed_heavy)
    xyz = bound.GetConformer().GetPositions()
    residue_xyz = [[position for _, position in source_residues.get(residue_key(r), [])]
                   for r in residues]
    geometry = compute_distances(residue_xyz, xyz, bound_heavy, feature_sets)

    ca, frames, frame_valid = backbone_frames(pdb, residues)
    cached_ca = np.concatenate([
        np.asarray(protein["chains"][chain]["ca_positions"]) for chain in protein["chain_order"]
    ])
    frame_valid &= np.linalg.norm(cached_ca - ca, axis=-1) < 0.02
    frames[~frame_valid] = 0
    orientation = orientation_targets(
        ca, frames, frame_valid, xyz, feature_sets, payload["feature_types"], bound,
    )
    for name in ("pharm_approach", "pharm_bound_direction"):
        mask = orientation[name + "_valid"]
        mask &= geometry["pharm_dist_valid"]
        orientation[name][~mask] = 0

    payload.update(
        geometry_policy=GEOMETRY_POLICY,
        orientation_policy=ORIENTATION_POLICY,
        geometry_atom_mapping_count=len(atom_maps),
        geometry_unique_features=sum(members is not None for members in feature_sets),
        protein_frames=torch.from_numpy(frames),
        protein_frame_valid=torch.from_numpy(frame_valid),
    )
    payload.update({name: torch.from_numpy(values) for name, values in (geometry | orientation).items()})
    validate_cached_tensors(payload, len(residues), len(features), len(payload["interaction_types"]))
    validate_v5(payload)


def reuse_v5(path, cid, data, protein_pt, ligand_pt, report, ligand_id, kinds):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (payload.get("complex_id") != cid or payload.get("format_version") != 5
            or payload.get("site_label_version") != 3
            or payload.get("label_policy") != LABEL_POLICY
            or payload.get("geometry_policy") != GEOMETRY_POLICY
            or payload.get("orientation_policy") != ORIENTATION_POLICY
            or tuple(payload.get("interaction_types", ())) != tuple(kinds)):
        raise ValueError("Label ID or policy differs")

    source = payload["source"]
    for key, input_path in {
        "protein_cache": protein_pt,
        "ligand_cache": ligand_pt,
        "report_xml": report,
        "analyzed_pdb": report.parent / source["analyzed_pdb_relpath"],
        "protein_pdb": data / cid / f"{cid}_protein.pdb",
        "pocket_pdb": data / cid / f"{cid}_pocket.pdb",
        "bound_sdf": data / cid / f"{cid}_ligand.sdf",
    }.items():
        verify_hash(input_path, source[key + "_sha256"])
    if select_ligand(report, ligand_id) != source["ligand_id"]:
        raise ValueError("Selected PLIP ligand changed")

    R, P = len(payload["residue_ids"]), len(payload["feature_types"])
    validate_cached_tensors(payload, R, P, len(kinds))
    validate_v5(payload)
    counts = summarize_labels(
        payload, payload["contacts"], payload["unresolved_contacts"], kinds,
        set(payload["pocket_rows"]),
    )
    return payload, counts


def generate_batch(ids, reports, data, protein_root, ligand_root, output, kinds, args):
    fields = manifest_fields(kinds) + [
        "site_distance_valid", "pharm_distance_valid", "frame_valid", "approach_valid", "direction_valid",
    ]
    manifest = output / "manifest.csv"
    marker = output / ".unified_label_policy"
    if not marker.exists():
        if any(output.glob("*.pt")) or manifest.exists():
            raise ValueError("Use an empty output directory for the first unified run")
        marker.write_text(ORIENTATION_POLICY + "\n")
    if marker.read_text().strip() != ORIENTATION_POLICY:
        raise ValueError("Output directory belongs to another label policy")

    previous = read_manifest_rows(manifest)
    requested = set(ids)
    untouched = [row for cid, row in previous.items() if cid not in requested] if args.complex_id else []
    replace_manifest(manifest, fields, untouched)

    failures = 0
    with manifest.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        for index, cid in enumerate(ids, 1):
            path = output / f"{cid}.pt"
            row = dict(complex_id=cid, status="failed", generation_action="failed")
            try:
                matches = reports.get(cid, [])
                if len(matches) != 1:
                    raise ValueError("Expected one successful PLIP report")
                report = Path(matches[0]).expanduser()
                if not report.is_absolute():
                    dataset_relative = data / report
                    report = dataset_relative if dataset_relative.is_file() else report.resolve()
                protein_pt = protein_root / cid / f"{cid}_protein.pt"
                ligand_pt = ligand_root / cid / f"{cid}_ligand.pt"
                inputs = (cid, data, protein_pt, ligand_pt, report, args.ligand_id, kinds)
                payload = None
                action = "generated"
                if args.resume and path.is_file():
                    try:
                        payload, counts = reuse_v5(path, *inputs)
                        action = "reused"
                    except Exception as exc:
                        logger.info("%s: rebuilding (%s)", cid, exc)
                if payload is None:
                    payload, counts = build_v5(*inputs)
                if not any(payload[key].any().item() for key in ("valid", "site_valid", "pharm_valid")):
                    raise ValueError("No valid interaction supervision")
                if action == "generated":
                    save_labels(payload, path)
                row.update(
                    counts, status="completed", generation_action=action, label_path=str(path),
                    skipped_plip_types=",".join(payload["skipped_plip_types"]),
                    water_available=payload["water_available"],
                    site_distance_valid=int(payload["site_dist_valid"].sum()),
                    pharm_distance_valid=int(payload["pharm_dist_valid"].sum()),
                    frame_valid=int(payload["protein_frame_valid"].sum()),
                    approach_valid=int(payload["pharm_approach_valid"].sum()),
                    direction_valid=int(payload["pharm_bound_direction_valid"].sum()),
                )
                logger.info("[%d/%d] %s %s", index, len(ids), cid, action)
            except Exception as exc:
                failures += 1
                row["error"] = f"{type(exc).__name__}: {exc}"
                logger.error("[%d/%d] %s: %s", index, len(ids), cid, row["error"])
            writer.writerow(row)
            handle.flush()
    logger.info("%d/%d complete | %s", len(ids) - failures, len(ids), manifest)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Dataset root containing complex folders and plip_summary.tsv.")
    parser.add_argument("--protein-cache-dir", type=Path,
                        help="Defaults to INPUT_DIR/saprot_embedding.")
    parser.add_argument("--ligand-cache-dir", type=Path,
                        help="Defaults to INPUT_DIR/shepherd_embeddings.")
    parser.add_argument("--interaction-types", nargs="+", default=INTERACTION_TYPES,
                        help="Interaction channels in training order. Defaults to all seven.")
    parser.add_argument("--complex-id", action="append", help="Restrict to an ID. Repeat to select several.")
    parser.add_argument("--ligand-id", help="Override the selected PLIP site.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination for V5 label caches.")
    parser.add_argument("--resume", action="store_true", help="Reuse complete caches with matching sources.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data = args.input_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    protein_root = (args.protein_cache_dir or data / "saprot_embedding").expanduser().resolve()
    ligand_root = (args.ligand_cache_dir or data / "shepherd_embeddings").expanduser().resolve()
    if output == data or output in (protein_root, ligand_root) or output.name.startswith(
        ("pair_labels_v2", "pair_labels_v3", "pair_labels_v4")
    ):
        parser.error("Use a separate V5 label output directory.")
    kinds = validate_interaction_types(args.interaction_types)

    reports = read_reports(data)
    ids = sorted(set(args.complex_id or reports))
    if not ids or any(not re.fullmatch(r"[0-9][A-Za-z0-9]{3}", cid) for cid in ids):
        parser.error("Expected four-character PDB IDs from --complex-id or plip_summary.tsv.")
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        return generate_batch(ids, reports, data, protein_root, ligand_root, output, kinds, args)


if __name__ == "__main__":
    raise SystemExit(main())
