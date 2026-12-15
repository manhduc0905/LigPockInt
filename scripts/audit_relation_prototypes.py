"""Compare F2 relation prototypes with training centroids and linear probes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from dataloader.PairDataset import PairDataset
import models.hierarchical_model as hierarchy
from models.trigonometry import forward_pair_example
from utils.utils import load_config, project_path


class LegacyXYZLigandAdapter(torch.nn.Module):
    """Reconstruct the XYZ adapter used by older F2 checkpoints."""

    def __init__(self, num_types, width):
        super().__init__()
        nn = torch.nn
        self.type_embedding = nn.Embedding(num_types, width)
        self.global_encoder = nn.Module()
        for name in ("surface_encoder", "atom_encoder"):
            setattr(self.global_encoder, name, nn.Sequential(nn.Linear(4, width // 2), nn.GELU()))
        self.fusion = nn.Sequential(
            nn.Linear(2 * width + 7, width), nn.GELU(), nn.Dropout(0.1), nn.LayerNorm(width)
        )

    def forward(self, pharm_types, pharm_positions, pharm_directions=None,
                surface=None, electrostatics=None, atom_positions=None,
                partial_charges=None, hidden=None):
        weight = self.type_embedding.weight

        def tensor(value, dtype=None):
            return torch.as_tensor(value, device=weight.device, dtype=dtype or weight.dtype)

        positions = tensor(pharm_positions)
        directions = torch.zeros_like(positions) if pharm_directions is None else tensor(pharm_directions)
        norms = directions.norm(dim=-1, keepdim=True)
        direction_mask = norms.squeeze(-1) > 1e-8
        directions = directions / norms.clamp_min(1e-8)
        atoms = tensor(atom_positions)
        center = atoms.mean(dim=0, keepdim=True)
        surface_inputs = torch.cat((tensor(surface) - center, tensor(electrostatics).reshape(-1, 1)), dim=-1)
        atom_inputs = torch.cat((atoms - center, tensor(partial_charges).reshape(-1, 1)), dim=-1)
        global_embedding = torch.cat((
            self.global_encoder.surface_encoder(surface_inputs).mean(dim=0, keepdim=True),
            self.global_encoder.atom_encoder(atom_inputs).mean(dim=0, keepdim=True),
        ), dim=-1)
        tokens = self.fusion(torch.cat((
            self.type_embedding(tensor(pharm_types, torch.long)),
            global_embedding.expand(len(positions), -1),
            positions - center,
            directions,
            direction_mask[:, None].to(positions.dtype),
        ), dim=-1))
        return dict(tokens=tokens, global_embedding=global_embedding, positions=positions,
                    directions=directions, direction_mask=direction_mask)


def pool_geometry_max(pair_hidden, distance_probs, near_bins, attention_logits=None):
    """Original F2 geometry pooling with a maximum-proximity gate."""
    proximity = distance_probs[..., :near_bins].sum(dim=-1)
    features = torch.cat((pair_hidden, distance_probs), dim=-1)
    weights = proximity if attention_logits is None else proximity * attention_logits.tanh().exp()
    residue_weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    pharm_weights = weights / weights.sum(dim=0, keepdim=True).clamp_min(1e-8)
    residue_strength = proximity.amax(dim=1, keepdim=True)
    pharm_strength = proximity.amax(dim=0).unsqueeze(-1)
    residues = torch.einsum("rp,rph->rh", residue_weights, features)
    pharms = torch.einsum("rp,rph->ph", pharm_weights, features)
    return (
        torch.cat((residues * residue_strength, residue_strength), dim=-1),
        torch.cat((pharms * pharm_strength, pharm_strength), dim=-1),
    )


def load_model(checkpoint, device, pooling):
    state = checkpoint["model_state_dict"]
    model = hierarchy.GeometryFirstInteractionModel(**checkpoint["model_kwargs"])
    type_count, width = state["ligand_adapter.type_embedding.weight"].shape
    legacy = (
        state["ligand_adapter.global_encoder.surface_encoder.0.weight"].shape[1] == 4
        and state["ligand_adapter.global_encoder.atom_encoder.0.weight"].shape[1] == 4
        and state["ligand_adapter.fusion.0.weight"].shape[1] == 2 * width + 7
    )
    if legacy:
        model.ligand_adapter = LegacyXYZLigandAdapter(type_count, width)
    model.load_state_dict(state, strict=True)
    if pooling == "auto":
        pooling = "max" if legacy else "current"
    if pooling == "max":
        hierarchy.pool_geometry = pool_geometry_max
    print(f"Ligand adapter: {'legacy XYZ' if legacy else 'current'} | pooling: {pooling}")
    return model.to(device).eval(), legacy, pooling


class NegativeSample:
    """Keep a bounded, uniform sample using independent random priorities."""

    def __init__(self, limit, rng):
        self.limit = limit
        self.rng = rng
        self.edges = []
        self.priorities = []
        self.size = 0

    def add(self, edges):
        if len(edges):
            self.edges.append(edges)
            self.priorities.append(self.rng.random(len(edges)))
            self.size += len(edges)
            if self.size > 2 * self.limit:
                self.compact()

    def compact(self):
        if not self.size:
            return None
        edges = np.concatenate(self.edges)
        priorities = np.concatenate(self.priorities)
        if self.size > self.limit:
            selected = np.argpartition(priorities, self.limit - 1)[:self.limit]
            edges, priorities = edges[selected], priorities[selected]
        self.edges, self.priorities = [edges], [priorities]
        self.size = len(edges)
        return edges


def split_indices(dataset, checkpoint):
    split = checkpoint.get("split")
    if not split or not split.get("train") or not split.get("val"):
        raise ValueError("Use a checkpoint with saved train and validation complex IDs.")
    by_id = {entry[0]: index for index, entry in enumerate(dataset.entries)}
    train, val = split["train"], split["val"]
    if len(set(train + val)) != len(train) + len(val):
        raise ValueError("Checkpoint splits contain duplicate or overlapping complex IDs.")
    missing = sorted(set(train + val) - by_id.keys())
    if missing:
        raise ValueError(f"{len(missing)} checkpoint complexes are missing from the dataset: {missing[:10]}")
    return [by_id[cid] for cid in train], [by_id[cid] for cid in val]


@torch.no_grad()
def iter_edges(model, dataset, indices, kinds, cutoff):
    for index in indices:
        example = dataset[index]
        if tuple(example["interaction_types"]) != kinds:
            raise ValueError("Dataset and checkpoint interaction channel orders differ.")
        near = example["pharm_dist_valid"] & (example["pharm_distances"] < cutoff)
        if not near.any():
            continue

        output = forward_pair_example(model, example, return_embeddings=True)
        edges = output["world_edge_tokens"]
        edge_mask = near.to(edges.device)
        prototypes = F.normalize(output["world_relation_tokens"].float(), dim=-1)
        edges = F.normalize(edges[edge_mask].float(), dim=-1)
        yield (
            edges.cpu().numpy(),
            example["targets"][near].bool().cpu().numpy(),
            example["valid"][near].bool().cpu().numpy(),
            (edges @ prototypes.T).cpu().numpy(),
            output["pair_logits"][edge_mask].float().cpu().numpy(),
        )


def fit_readouts(samples, kinds, max_negatives, seed):
    rng = np.random.default_rng(seed)
    negatives = [NegativeSample(max_negatives, rng) for _ in kinds]
    positives = [[] for _ in kinds]
    counts = np.zeros((len(kinds), 2), dtype=np.int64)
    for edges, targets, valid, _, _ in samples:
        for k in range(len(kinds)):
            pos = targets[:, k] & valid[:, k]
            neg = ~targets[:, k] & valid[:, k]
            counts[k] += (pos.sum(), neg.sum())
            if pos.any():
                positives[k].append(edges[pos])
            negatives[k].add(edges[neg])

    readouts = []
    for k, kind in enumerate(kinds):
        pos = np.concatenate(positives[k]) if positives[k] else None
        neg = negatives[k].compact()
        centroid = probe = None
        if pos is not None:
            center = pos.mean(axis=0)
            norm = np.linalg.norm(center)
            if norm > 1e-8:
                centroid = center / norm
            if neg is not None:
                y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
                probe = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
                probe.fit(np.concatenate((pos, neg)), y)
        print(f"{kind}: {counts[k, 0]} training positives, {counts[k, 1]} labeled negatives")
        readouts.append((centroid, probe, 0 if neg is None else len(neg)))
    return readouts, counts


def evaluate_readouts(samples, readouts, counts, kinds, prototypes):
    names = ("labels", "prototype_cosine", "typed_logit", "centroid_cosine", "linear_probe")
    collected = [{name: [] for name in names} for _ in kinds]
    for edges, targets, valid, cosine, logits in samples:
        for k, (centroid, probe, _) in enumerate(readouts):
            mask = valid[:, k]
            if not mask.any():
                continue
            pairs = edges[mask]
            scores = collected[k]
            scores["labels"].append(targets[mask, k])
            scores["prototype_cosine"].append(cosine[mask, k])
            scores["typed_logit"].append(logits[mask, k])
            if centroid is not None:
                scores["centroid_cosine"].append(pairs @ centroid)
            if probe is not None:
                scores["linear_probe"].append(probe.decision_function(pairs))

    rows = []
    for k, kind in enumerate(kinds):
        scores = {name: np.concatenate(values) if values else np.array([])
                  for name, values in collected[k].items()}
        labels = scores.pop("labels")
        centroid, _, sampled_negatives = readouts[k]
        row = dict(
            interaction=kind, train_positive=int(counts[k, 0]), train_negative=int(counts[k, 1]),
            probe_train_negative=sampled_negatives, val_positive=int(labels.sum()),
            val_negative=int((~labels.astype(bool)).sum()),
            val_prevalence=float(labels.mean()) if len(labels) else None,
            prototype_centroid_cosine=float(prototypes[k] @ centroid) if centroid is not None else None,
        )
        pos = labels.astype(bool)
        cosine = scores["prototype_cosine"]
        row["prototype_positive_mean"] = float(cosine[pos].mean()) if pos.any() else None
        row["prototype_negative_mean"] = float(cosine[~pos].mean()) if (~pos).any() else None
        row["prototype_cosine_gap"] = (
            row["prototype_positive_mean"] - row["prototype_negative_mean"]
            if pos.any() and (~pos).any() else None
        )
        for name, values in scores.items():
            row[f"{name}_ap"] = (
                float(average_precision_score(labels, values))
                if len(values) and pos.any() and (~pos).any() else None
            )
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--pooling", choices=("auto", "max", "current"), default="auto",
        help="Auto uses the original max gate for legacy XYZ checkpoints. "
             "Use current to retain the pooling code in your installed model.",
    )
    parser.add_argument("--cutoff", type=float, default=8.0)
    parser.add_argument("--max-probe-negatives", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not np.isfinite(args.cutoff) or args.cutoff <= 0 or args.max_probe_negatives <= 0:
        parser.error("Use a finite positive cutoff and a positive negative-sample limit.")

    cfg = load_config(project_path(args.config))
    checkpoint_path = project_path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_kwargs = checkpoint["model_kwargs"]
    kinds = tuple(model_kwargs["interaction_types"])
    cfg["pair"].update(
        interaction_types=kinds, require_geometry_labels=True, require_dense_labels=True,
    )
    if checkpoint.get("label_policy"):
        cfg["pair"]["require_label_policy"] = checkpoint["label_policy"]
    dataset = PairDataset.from_config(cfg)
    train, val = split_indices(dataset, checkpoint)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, legacy, pooling = load_model(checkpoint, device, args.pooling)
    prototypes = F.normalize(model.alignment_head.relation_embeddings.detach().float(), dim=-1).cpu().numpy()

    readouts, counts = fit_readouts(
        iter_edges(model, dataset, train, kinds, args.cutoff),
        kinds, args.max_probe_negatives, args.seed,
    )
    rows = evaluate_readouts(
        iter_edges(model, dataset, val, kinds, args.cutoff),
        readouts, counts, kinds, prototypes,
    )
    # Use an identical set of channels for every head-to-head macro comparison.
    ap_keys = [key for key in rows[0] if key.endswith("_ap")]
    common = [row for row in rows if all(row[key] is not None for key in ap_keys)]
    macro = {key: float(np.mean([row[key] for row in common])) if common else None for key in ap_keys}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "relation_audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        checkpoint=str(checkpoint_path), epoch=checkpoint.get("epoch"),
        cutoff_angstrom=args.cutoff, train_complexes=len(train), val_complexes=len(val),
        seed=args.seed, max_probe_negatives=args.max_probe_negatives,
        legacy_xyz_adapter=legacy, pooling=pooling,
        common_types=[row["interaction"] for row in common], macro_ap=macro,
        prototype_types=kinds, prototype_cosine=(prototypes @ prototypes.T).tolist(),
    )
    if np.isclose(args.cutoff, 8.0):
        reference = checkpoint.get("evaluation_metrics", {})
        summary["saved_validation_near_ap_comparison"] = {
            row["interaction"]: {
                "saved": reference[f"near_{row['interaction']}_auprc"],
                "audit": row["typed_logit_ap"],
            }
            for row in rows if reference.get(f"near_{row['interaction']}_auprc") is not None
        }
    (args.output_dir / "relation_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(macro, indent=2))


if __name__ == "__main__":
    main()
