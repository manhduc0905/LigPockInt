"""Load aligned SaProt, ShEPhERD, pair labels and residue-site labels.

By default each complex yields [R, D] protein embeddings, ligand features,
[R, P, K] pair targets/mask and [R] site targets/mask. The site tensors are
required when the site loss or outside-pocket alignment negatives are enabled.
"""

import argparse
import csv
import hashlib
import logging
import json
from io import BytesIO

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from models.protein_encoder import pack_saprot
from utils.utils import LIGAND_FIELDS, load_config, project_path

from utils.interaction_vocab import LEGACY_INTERACTION_TYPES, validate_interaction_types
# Keep the old public name for external four-channel scripts.
INTERACTION_TYPES = LEGACY_INTERACTION_TYPES
logger = logging.getLogger(__name__)
SPLIT_NAMES = ("train", "val", "test")


def _load_input(path, expected_hash):
    """Check exactly the cache bytes used when constructing supervision."""
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError(f"Cache changed since label generation: {path}. Rebuild the labels.")
    return torch.load(BytesIO(payload), map_location="cpu", weights_only=False)


def _validate_targets(targets, valid, shape, name):
    """Check shape, binary values, and the validity mask for either task."""
    if targets.shape != shape or valid.shape != shape or valid.dtype != torch.bool:
        raise ValueError(f"Expected {name} targets and Boolean mask of shape {shape}")
    if not ((targets == 0) | (targets == 1)).all():
        raise ValueError(f"Expected binary {name} targets")
    if ((targets == 1) & ~valid).any():
        raise ValueError(f"A positive {name} target is hidden by the valid mask")


class PairDataset(Dataset):
    """Return one complex, preserving the stored residue and feature order."""

    def __init__(
        self, data_dir, *, protein_dir=None, ligand_dir=None, label_dir=None,
        require_site_labels=False, require_dense_labels=False,
        interaction_types=LEGACY_INTERACTION_TYPES, require_label_policy=None,
        require_geometry_labels=False, require_orientation_labels=False,
    ):
        root = project_path(data_dir)
        protein_dir = project_path(protein_dir or root / "saprot_embeddings_v2")
        ligand_dir = project_path(ligand_dir or root / "shepherd_embeddings_v2")
        label_dir = project_path(label_dir or root / "pair_labels_v2")
        self.require_site_labels = require_site_labels
        self.require_dense_labels = require_dense_labels
        self.interaction_types = validate_interaction_types(interaction_types)
        self.require_label_policy = require_label_policy
        self.require_geometry_labels = require_geometry_labels
        self.require_orientation_labels = require_orientation_labels

        for directory in (protein_dir, ligand_dir, label_dir):
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing cache directory: {directory}")

        # A batch manifest excludes stale files left by an unsuccessful rerun.
        # When generating one selected complex, the folder may contain just .pt files.
        manifest = label_dir / "manifest.csv"
        completed = None
        if manifest.is_file():
            with manifest.open(encoding="utf-8-sig", newline="") as handle:
                completed = {
                    row["complex_id"]
                    for row in csv.DictReader(handle)
                    if row["status"] == "completed"
                }

        self.entries = []
        for label_path in sorted(label_dir.glob("*.pt")):
            complex_id = label_path.stem
            if completed is not None and complex_id not in completed:
                continue
            protein_path = protein_dir / complex_id / f"{complex_id}_protein.pt"
            ligand_path = ligand_dir / complex_id / f"{complex_id}_ligand.pt"
            missing = [path for path in (protein_path, ligand_path) if not path.is_file()]
            if missing:
                logger.warning("Skipping %s because inputs are missing: %s", complex_id, missing)
                continue
            self.entries.append((complex_id, label_path, protein_path, ligand_path))

        if not self.entries:
            raise ValueError(f"No completed labels with both input caches under {label_dir}")

    @classmethod
    def from_config(cls, cfg):
        settings = cfg.get("pair", {})
        split_dirs = settings.get("split_dirs")
        if split_dirs is not None:
            if not isinstance(split_dirs, dict) or set(split_dirs) != set(SPLIT_NAMES):
                raise ValueError("pair.split_dirs must specify train, val, and test directories")

            folder_settings = dict(settings)
            folder_settings.pop("split_dirs")
            datasets = {}
            for name in SPLIT_NAMES:
                root = project_path(split_dirs[name])
                datasets[name] = cls.from_config({
                    "data": root,
                    "embedding_output": root / settings.get("split_protein_subdir", "saprot_embeddings"),
                    "model": {"shepherd": {
                        "smiles_output": root / settings.get("split_ligand_subdir", "shepherd_embeddings"),
                    }},
                    "pair": dict(folder_settings, label_dir=root / settings.get(
                        "split_label_subdir", "pair_labels_v5_unified"
                    )),
                })
            split = {
                name: [entry[0] for entry in datasets[name].entries] for name in SPLIT_NAMES
            }
            ids = [cid for name in SPLIT_NAMES for cid in split[name]]
            if len({cid.casefold() for cid in ids}) != len(ids):
                raise ValueError("Duplicate complex IDs across split directories")
            dataset = datasets["train"]
            dataset.entries = [entry for name in SPLIT_NAMES for entry in datasets[name].entries]
            dataset.folder_split = split
            return dataset

        # Alignment can use reliable site negatives even with the site head
        # loss disabled, so request the same cached site tensors in that case.
        require_alignment_sites = (
            float(settings.get("alignment_weight", 0.0)) > 0
            and settings.get("alignment_outside_negatives", 0) > 0
            and float(settings.get("alignment_pharm_to_residue_weight", 1.0)) > 0
        )
        return cls(
            cfg["data"],
            protein_dir=cfg.get("embedding_output"),
            ligand_dir=cfg.get("model", {}).get("shepherd", {}).get("smiles_output") or cfg.get("shepherd", {}).get("smiles_output"),
            require_dense_labels=settings.get("require_dense_labels", False),
            interaction_types=settings.get("interaction_types", LEGACY_INTERACTION_TYPES),
            require_label_policy=settings.get("require_label_policy"),
            require_geometry_labels=settings.get("require_geometry_labels", False),
            require_orientation_labels=settings.get("require_orientation_labels", False),
            label_dir=settings.get("label_dir"),
            require_site_labels=settings.get("require_geometry_labels", False) or float(settings.get("site_weight", 1.0)) > 0 or require_alignment_sites,
        )

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        complex_id, label_path, protein_path, ligand_path = self.entries[index]
        try:
            labels = torch.load(label_path, map_location="cpu", weights_only=False)
            if labels.get("complex_id", complex_id) != complex_id:
                raise ValueError("Label complex ID does not match its filename")
            if tuple(labels["interaction_types"]) != self.interaction_types:
                raise ValueError(f"Expected interaction channels in this order: {self.interaction_types}")

            if self.require_label_policy and labels.get("label_policy") != self.require_label_policy:
                raise ValueError("Label policy differs; regenerate labels with the new generator")
            source = labels["source"]
            protein = _load_input(protein_path, source["protein_cache_sha256"])
            ligand = _load_input(ligand_path, source["ligand_cache_sha256"])
            if ligand.get("profile_source") != "smiles":
                raise ValueError("Expected a ligand profile generated from SMILES")

            # The target residue axis follows the saved chain order.
            packed = pack_saprot(protein)
            embeddings = packed["embeddings"]
            residue_ids = []
            for chain_id in packed["chain_order"]:
                chain = protein["chains"][chain_id]
                if len(chain["residue_ids"]) != len(chain["embeddings"]):
                    raise ValueError(f"Residue IDs and embeddings differ for chain {chain_id!r}")
                residue_ids.extend(chain["residue_ids"])
            if residue_ids != list(labels["residue_ids"]):
                raise ValueError("Saved label residue order differs from the protein cache")

            # Geometry is optional for old caches. Preserve the exact chain
            # and residue order already checked against the supervision.
            ca_chunks = [protein["chains"][cid].get("ca_positions")
                         for cid in packed["chain_order"]]
            ca_positions = None
            if all(chunk is not None for chunk in ca_chunks):
                chunks = [torch.as_tensor(x, dtype=torch.float32) for x in ca_chunks]
                if any(x.shape != (len(protein["chains"][cid]["embeddings"]), 3)
                       for cid, x in zip(packed["chain_order"], chunks)):
                    raise ValueError("C-alpha coordinates and embedding rows disagree")
                ca_positions = torch.cat(chunks, dim=0)
                if not torch.isfinite(ca_positions).all():
                    raise ValueError("Nonfinite cached C-alpha coordinates")

            # Only SMILES-derived descriptor tensors go into LigandAdapter.
            ligand_features = {name: ligand.get(name) for name in LIGAND_FIELDS}
            positions = ligand_features["pharm_positions"]
            types = ligand_features["pharm_types"]
            if (
                positions is None or positions.ndim != 2 or positions.shape[1] != 3
                or not len(positions) or types is None or types.shape != (len(positions),)
            ):
                raise ValueError("Expected pharmacophore positions [P>0, 3] and types [P]")

            targets, valid = labels["targets"], labels["valid"]
            shape = (len(embeddings), len(positions), len(self.interaction_types))
            _validate_targets(targets, valid, shape, "pair")

            example = {
                "complex_id": complex_id,
                "interaction_types": self.interaction_types,
                "label_policy": labels.get("label_policy"),
                "protein_embeddings": embeddings,
                "ligand_features": ligand_features,
                "targets": targets.float(),
                "valid": valid,
                # Metadata aligned with the token rows, used only for visualization.
                "residue_ids": residue_ids,
                "pharm_type_names": ligand.get("pharm_type_names"),
            }

            if ca_positions is not None:
                example["protein_ca_positions"] = ca_positions

            # Older pair-only caches are usable with pair.site_weight: 0.0.
            site_targets = labels.get("site_targets")
            site_valid = labels.get("site_valid")
            if site_targets is None and site_valid is None:
                if self.require_site_labels:
                    raise ValueError("Missing site labels. Rerun scripts.generate_pair_labels.")
            else:
                if site_targets is None or site_valid is None:
                    raise ValueError("Incomplete site label cache")
                _validate_targets(site_targets, site_valid, (len(embeddings),), "site")
                # Every mapped pair implies a site positive at that residue.
                mapped_rows = ((targets == 1) & valid).any(dim=2).any(dim=1)
                if (mapped_rows & ((site_targets != 1) | ~site_valid)).any():
                    raise ValueError("A mapped pair positive is missing its residue-level positive")
                example.update(site_targets=site_targets.float(), site_valid=site_valid)

            # V3 stores direct pharmacophore labels, including inactive features.
            if labels.get("format_version") in (3, 4, 5):
                pt, pv = labels["pharm_targets"], labels["pharm_valid"]
                _validate_targets(pt, pv, shape[:2], "pharmacophore")
                if not torch.equal(pt.bool(), ((targets == 1) & valid).any(-1)):
                    raise ValueError("Pharmacophore and typed positives disagree")
                if "site_targets" in example and (pt.bool().any(dim=1) & (~example["site_valid"] | (example["site_targets"] != 1))).any():
                    raise ValueError("Pharmacophore positive contradicts residue label")
                example.update(pharm_targets=pt.float(), pharm_valid=pv)
            elif self.require_dense_labels:
                raise ValueError("Expected explicit v3 pharmacophore labels")
            # V4 adds target-only geometry; these fields are deliberately
            # separate from protein_embeddings and ligand_features.
            if labels.get("format_version") in (4, 5):
                if labels.get("geometry_policy") != "min_observed_heavy_atom_distance_v4":
                    raise ValueError("Unknown V4 geometry policy")
                for name, mask, expected in (
                    ("site_distances", "site_dist_valid", shape[:1]),
                    ("pharm_distances", "pharm_dist_valid", shape[:2]),
                ):
                    d, m = labels[name], labels[mask]
                    if d.shape != expected or m.shape != expected or m.dtype != torch.bool:
                        raise ValueError(f"Invalid geometry shape: {name}")
                    if not torch.isfinite(d).all() or (d < 0).any() or (d[~m] != 0).any():
                        raise ValueError(f"Invalid geometry values: {name}")
                    example[name], example[mask] = d.float(), m
            elif self.require_geometry_labels:
                raise ValueError("Expected V4 geometric labels")
            if self.require_orientation_labels and labels.get("format_version") != 5:
                raise ValueError("Expected V5 orientation labels")
            if labels.get("format_version") == 5:
                if labels.get("orientation_policy") != "backbone_local_approach_v5":
                    raise ValueError("Unexpected orientation policy")
                for key in ("protein_frames", "protein_frame_valid", "pharm_approach",
                            "pharm_approach_valid", "pharm_bound_direction",
                            "pharm_bound_direction_valid", "pharm_bound_direction_axial"):
                    example[key] = labels[key]
            if not any(example[m].any() for m in ("valid", "site_valid", "pharm_valid") if m in example):
                raise ValueError("No valid supervision in complex")
            return example

        except Exception as exc:
            raise RuntimeError(f"Failed to load {complex_id}: {exc}") from exc


def _loader(dataset, cfg, *, shuffle=False):
    settings = cfg.get("pair", {})
    workers = settings.get("num_workers", 0)
    # Keep worker processes alive across epochs and prefetch on the CPU.
    worker_options = {}
    if workers > 0:
        worker_options = {
            "persistent_workers": settings.get("persistent_workers", True),
            "prefetch_factor": settings.get("prefetch_factor", 2),
        }
    return DataLoader(
        dataset,
        # Each protein and ligand has different numbers of tokens.
        batch_size=None,
        shuffle=shuffle,
        num_workers=workers,
        **worker_options,
        generator=torch.Generator().manual_seed(settings.get("seed", 42)),
    )


def make_pair_loader(cfg):
    """Load all completed complexes for the pilot or data audit."""
    dataset = PairDataset.from_config(cfg)
    folder_split = getattr(dataset, "folder_split", None)
    if folder_split is not None:
        dataset = Subset(dataset, range(len(folder_split["train"])))
    return _loader(dataset, cfg)


def make_pair_loaders(cfg):
    """Return train, validation, test loaders and their exact complex IDs."""
    dataset = PairDataset.from_config(cfg)
    split_file = cfg.get("pair", {}).get("split_file")
    folder_split = getattr(dataset, "folder_split", None)
    split = folder_split
    if split_file:
        with project_path(split_file).open() as handle:
            split = json.load(handle)
    if split is not None or split_file:
        if not isinstance(split, dict) or set(split) != set(SPLIT_NAMES):
            raise ValueError("Split file must contain train, val and test")
        if any(not isinstance(split[name], list) or not split[name] for name in SPLIT_NAMES):
            raise ValueError("Each split must be a nonempty list of complex IDs")
        ids = [cid for name in SPLIT_NAMES for cid in split[name]]
        if any(not isinstance(cid, str) or not cid.strip() for cid in ids):
            raise ValueError("Split IDs must be nonempty strings")
        if len({cid.casefold() for cid in ids}) != len(ids):
            raise ValueError("Split contains duplicate complex IDs")
        by_id = {entry[0]: i for i, entry in enumerate(dataset.entries)}
        missing = set(ids) - by_id.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} split complexes: {sorted(missing)[:20]}")
        if folder_split is not None:
            for name in SPLIT_NAMES:
                misplaced = set(split[name]) - set(folder_split[name])
                if misplaced:
                    raise ValueError(f"Complexes outside the {name} directory: {sorted(misplaced)[:20]}")
        loaders = [
            _loader(Subset(dataset, [by_id[cid] for cid in split[name]]),
                    cfg, shuffle=name == "train")
            for name in SPLIT_NAMES
        ]
        return (*loaders, split)
    n = len(dataset)
    if n < 3:
        raise ValueError("Need at least three complexes to split. Use pilot mode for a single complex.")

    # Split by complex, with roughly 10% each for validation and testing.
    n_holdout = max(1, n // 10)
    seed = cfg.get("pair", {}).get("seed", 42)
    train, val, test = random_split(
        dataset, [n - 2 * n_holdout, n_holdout, n_holdout],
        generator=torch.Generator().manual_seed(seed),
    )
    split = {
        name: [dataset.entries[i][0] for i in subset.indices]
        for name, subset in (("train", train), ("val", val), ("test", test))
    }
    return _loader(train, cfg, shuffle=True), _loader(val, cfg), _loader(test, cfg), split


def label_counts(targets, valid):
    return (
        (valid & (targets == 1)).sum().item(),
        (valid & (targets == 0)).sum().item(),
        (~valid).sum().item(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit cached pair and site labels.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    for example in make_pair_loader(load_config(project_path(args.config))):
        positive, negative, ignored = label_counts(example["targets"], example["valid"])
        print(
            f"{example['complex_id']} {tuple(example['targets'].shape)} | "
            f"pair +{positive} -{negative} masked={ignored}",
            end="",
        )
        if "site_targets" in example:
            positive, negative, ignored = label_counts(example["site_targets"], example["site_valid"])
            print(f" | site +{positive} -{negative} masked={ignored}", end="")
        print()
