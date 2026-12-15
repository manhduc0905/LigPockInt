"""Lightweight, sparse TANKBind-inspired pair refinement.

Only internal protein and unposed-ligand distances and orientations are used. There are no
experimental ligand coordinates, PLIP masks or labels in this module.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


def validate_trigonometry(config=None):
    """Resolve YAML defaults and catch invalid options at initialization."""
    options = dict(enabled=False, num_layers=1, triangle_dim=32, num_rbf=16,
                   protein_max_distance=24.0, ligand_max_distance=24.0,
                   protein_neighbors=16, dropout=0.1, initial_residual_scale=0.1,
                   pair_attention=False, num_attention_heads=4,
                   transition_multiplier=2, chunk_size=64,
                   ligand_orientation=False, protein_orientation=False)
    config = {} if config is None else config
    if not isinstance(config, dict):
        raise ValueError("trigonometry must be a mapping")
    if set(config) - set(options):
        raise ValueError(f"Unknown trigonometry options: {set(config) - set(options)}")
    options.update(config)
    for name in ("enabled", "pair_attention", "ligand_orientation", "protein_orientation"):
        if type(options[name]) is not bool:
            raise ValueError(f"trigonometry.{name} must be Boolean")
    for name in ("num_layers", "triangle_dim", "num_rbf", "protein_neighbors",
                 "num_attention_heads", "transition_multiplier", "chunk_size"):
        if type(options[name]) is not int or options[name] < (2 if name == "num_rbf" else 1):
            raise ValueError(f"Invalid trigonometry.{name}")
    for name in ("protein_max_distance", "ligand_max_distance",
                 "initial_residual_scale", "dropout"):
        if not math.isfinite(options[name]):
            raise ValueError(f"Nonfinite trigonometry.{name}")
    if min(options["protein_max_distance"], options["ligand_max_distance"]) <= 0:
        raise ValueError("Distance range must be positive")
    if not 0 <= options["dropout"] < 1 or not 0 < options["initial_residual_scale"] < 1:
        raise ValueError("Invalid dropout or initial residual scale")
    return options


class DistanceEncoder(nn.Module):
    """Encode a scalar distance with smooth radial basis functions."""
    def __init__(self, bins, maximum, dim):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0, maximum, bins))
        self.maximum = maximum
        self.sigma = maximum / (bins - 1)
        self.projection = nn.Linear(bins, dim)

    def forward(self, distances):
        # Clamp overflow to the last center rather than losing all RBF signal.
        d = distances.clamp(0, self.maximum).unsqueeze(-1)
        rbf = torch.exp(-0.5 * ((d - self.centers) / self.sigma).square())
        return self.projection(rbf)


def protein_neighbors(positions, count, chunk_size):
    """Exact spatial kNN, excluding self; never allocate [R,R,T]."""
    R = len(positions)
    count = min(count, R - 1)
    indices, distances = [], []
    for start in range(0, R, chunk_size):
        end = min(start + chunk_size, R)
        d = torch.cdist(positions[start:end], positions)
        row = torch.arange(end - start, device=positions.device)
        d[row, row + start] = float("inf")
        values, ids = d.topk(count, dim=-1, largest=False)
        indices.append(ids)
        distances.append(values)
    return torch.cat(indices), torch.cat(distances)


class GatedProjection(nn.Module):
    """Channelwise gated transformation of an existing pair state."""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.value = nn.Linear(input_dim, output_dim)
        self.gate = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.value(x) * self.gate(x).sigmoid()


class TriangleUpdate(nn.Module):
    """One sparse protein / dense ligand triangle update and transition."""
    def __init__(self, hidden_dim, options):
        super().__init__()
        t = options["triangle_dim"]
        drop = options["dropout"]
        self.chunk_size = options["chunk_size"]
        self.norm = nn.LayerNorm(hidden_dim)
        self.protein_path = GatedProjection(hidden_dim, t)
        self.ligand_path = GatedProjection(hidden_dim, t)
        self.output = nn.Sequential(nn.LayerNorm(t), nn.Linear(t, hidden_dim))
        self.output_gate = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(drop)
        scale = options["initial_residual_scale"]
        self.residual_gate = nn.Parameter(torch.tensor(math.log(scale / (1 - scale))))

        self.attention = None
        if options["pair_attention"]:
            self.attention_norm = nn.LayerNorm(hidden_dim)
            self.attention = nn.MultiheadAttention(
                hidden_dim, options["num_attention_heads"], dropout=drop,
                batch_first=True,
            )
        inner = hidden_dim * options["transition_multiplier"]
        self.transition = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, inner),
            nn.GELU(), nn.Dropout(drop), nn.Linear(inner, hidden_dim),
        )

    def forward(self, pair, neighbors, gr, gp):
        # pair [R,P,H], neighbors [R,N], gr [R,N,T], gp [P,P,T].
        z = self.norm(pair)
        a, b = self.protein_path(z), self.ligand_path(z)

        # Protein triangle: neighbor pair Z[k,j] times geometric edge G[i,k].
        # Chunk residue rows to limit the temporary gather [chunk,N,P,T].
        messages = []
        n = neighbors.shape[1]
        for start in range(0, len(pair), self.chunk_size) if n else ():
            sl = slice(start, start + self.chunk_size)
            messages.append(torch.einsum(
                "int,injt->ijt", gr[sl], a[neighbors[sl]],
            ) / math.sqrt(max(n, 1)))
        protein = torch.cat(messages, dim=0) if n else torch.zeros_like(a)

        # Ligand triangle: Z[i,k] times internal ligand edge G[k,j].
        ligand = torch.einsum("ikt,kjt->ijt", b, gp) / math.sqrt(max(pair.shape[1] - 1, 1))
        scale = self.residual_gate.sigmoid()
        pair = pair + scale * self.dropout(self.output(protein + ligand)
                                            * self.output_gate(z).sigmoid())

        # Optional attention between the P pair states at the SAME residue.
        if self.attention is not None:
            x = self.attention_norm(pair)
            update, _ = self.attention(x, x, x, need_weights=False)
            pair = pair + scale * self.dropout(update)

        return pair + scale * self.dropout(self.transition(pair))


def ligand_angular_features(positions, directions, axial=None):
    """Internal invariant angles on directed ligand edges k -> j.

    Unknown or zero directions are masked. Aromatic normals are unsigned axes.
    If the type vocabulary is unavailable, treat all directions as unsigned.
    """
    if directions is None:
        return positions.new_zeros(len(positions), len(positions), 6)
    directions = torch.as_tensor(directions, device=positions.device, dtype=positions.dtype)
    known = directions.norm(dim=-1) > 1e-8
    unit = F.normalize(directions, dim=-1)
    delta = positions[None, :, :] - positions[:, None, :]
    distinct = delta.norm(dim=-1) > 1e-8
    ray = F.normalize(delta, dim=-1)
    source = (unit[:, None] * ray).sum(-1)
    target = -(unit[None, :] * ray).sum(-1)
    facing = unit @ unit.T
    if axial is None:
        axial = torch.ones_like(known)
    source = torch.where(axial[:, None], source.abs(), source)
    target = torch.where(axial[None, :], target.abs(), target)
    facing = torch.where(axial[:, None] | axial[None, :], facing.abs(), facing)
    source_valid = known[:, None] & distinct
    target_valid = known[None, :] & distinct
    both = known[:, None] & known[None, :]
    return torch.stack((source * source_valid, target * target_valid, facing * both,
                        source_valid.float(), target_valid.float(), both.float()), dim=-1)


def protein_frame_features(ca, neighbors, frames, valid):
    """Relative directions and rotations; [R,N,17], no ligand coordinates."""
    delta = F.normalize(ca[neighbors] - ca[:, None], dim=-1)
    source = torch.einsum("rij,rni->rnj", frames, delta)
    target = torch.einsum("rnij,rni->rnj", frames[neighbors], -delta)
    rotation = frames[:, None].transpose(-1, -2) @ frames[neighbors]
    a, b = valid[:, None].expand_as(neighbors), valid[neighbors]
    return torch.cat((source * a[..., None], target * b[..., None],
                      rotation.flatten(-2) * (a & b)[..., None],
                      a[..., None].float(), b[..., None].float()), dim=-1)


class TrigonometryRefinement(nn.Module):
    """Build geometry once per complex; reuse it for every refinement block."""
    def __init__(self, hidden_dim, config):
        super().__init__()
        self.options = validate_trigonometry(config)
        o = self.options
        t, bins = o["triangle_dim"], o["num_rbf"]
        self.protein_encoder = DistanceEncoder(bins, o["protein_max_distance"], t)
        self.ligand_encoder = DistanceEncoder(bins, o["ligand_max_distance"], t)
        self.protein_orientation_encoder = nn.Linear(17, t, bias=False) if o["protein_orientation"] else None
        self.orientation_encoder = nn.Linear(6, t, bias=False) if o["ligand_orientation"] else None
        self.blocks = nn.ModuleList(TriangleUpdate(hidden_dim, o) for _ in range(o["num_layers"]))

    def forward(self, pair, ca_positions, pharm_positions, *, pharm_directions=None, axial=None, protein_frames=None, protein_frame_valid=None):
        R, P, _ = pair.shape
        if ca_positions is None:
            raise ValueError("Trigonometry requires protein_ca_positions aligned to SaProt rows")
        ca = torch.as_tensor(ca_positions, device=pair.device, dtype=torch.float32)
        pharm = torch.as_tensor(pharm_positions, device=pair.device, dtype=torch.float32)
        if ca.shape != (R, 3) or pharm.shape != (P, 3):
            raise ValueError("Expected coordinate shapes [R,3] and [P,3] matching pair axes")
        if not torch.isfinite(ca).all() or not torch.isfinite(pharm).all():
            raise ValueError("Nonfinite internal coordinates")
        o = self.options
        # Coordinates are fixed descriptors, not trainable or intermolecular.
        with torch.no_grad():
            neighbors, distances = protein_neighbors(ca, o["protein_neighbors"], o["chunk_size"])
            ligand_dist = torch.cdist(pharm, pharm)
        gr = self.protein_encoder(distances)
        if self.protein_orientation_encoder is not None:
            if protein_frames is None or protein_frame_valid is None:
                raise ValueError("protein_orientation requires V5 backbone frames")
            frames = torch.as_tensor(protein_frames, device=pair.device, dtype=ca.dtype)
            valid = torch.as_tensor(protein_frame_valid, device=pair.device, dtype=torch.bool)
            gr = gr + self.protein_orientation_encoder(
                protein_frame_features(ca, neighbors, frames, valid)
            )
        gp = self.ligand_encoder(ligand_dist)
        if self.orientation_encoder is not None:
            gp = gp + self.orientation_encoder(ligand_angular_features(
                pharm, pharm_directions, axial
            ))
        # Exclude diagonal self messages; this also handles a single feature.
        gp = gp.masked_fill(torch.eye(P, dtype=torch.bool, device=pair.device)[..., None], 0)
        for block in self.blocks:
            pair = block(pair, neighbors, gr, gp)
        return pair


def forward_pair_example(model, example, **kwargs):
    """Share the model-input contract between training and visualization."""
    if getattr(model, "trigonometry", None) is not None:
        kwargs["protein_ca_positions"] = example.get("protein_ca_positions")
        if model.trigonometry.options.get("protein_orientation") or getattr(model, "approach_head", None) is not None:
            kwargs["protein_frames"] = example.get("protein_frames")
            kwargs["protein_frame_valid"] = example.get("protein_frame_valid")
    return model(example["protein_embeddings"], example["ligand_features"], **kwargs)
