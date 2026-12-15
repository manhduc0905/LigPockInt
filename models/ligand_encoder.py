"""Rigid-motion-invariant scalar ligand tokens for LigPockInt."""

import torch
from torch import nn

# Generate global embedding of the whole ligand
# Output: [1, 128]
class GlobalLigandEncoder(nn.Module):
    """Pool radial geometry with ESP and partial-charge features."""

    def __init__(self, d=128):
        super().__init__()
        if d % 2:
            raise ValueError("Embedding dimension must be even")

        self.surface_encoder = nn.Sequential(nn.Linear(2, d // 2), nn.GELU())
        self.atom_encoder = nn.Sequential(nn.Linear(2, d // 2), nn.GELU())

    def forward(self, surface, electrostatics, atom_positions, partial_charges):
        # Positions are relative to the atom centroid.
        surface_features = torch.cat(
            (surface.norm(dim=-1, keepdim=True), electrostatics.reshape(-1, 1)),
            dim=-1,
        )
        atom_features = torch.cat(
            (atom_positions.norm(dim=-1, keepdim=True), partial_charges.reshape(-1, 1)),
            dim=-1,
        )
        return torch.cat(
            (
                self.surface_encoder(surface_features).mean(dim=0, keepdim=True),
                self.atom_encoder(atom_features).mean(dim=0, keepdim=True),
            ),
            dim=-1,
        )

# Generate local chemical representations around each pharmacophore
# Neighborhood distance = cutoff
# 
class LocalLigandEncoder(nn.Module):
    """Pool nearby point properties in radial shells around each pharmacophore."""

    def __init__(self, d, cutoff=6.0, num_radial=8):
        super().__init__()
        self.cutoff = cutoff
        self.width = cutoff / (num_radial - 1)
        self.register_buffer("centers", torch.linspace(0, cutoff, num_radial))
        self.atom_encoder = nn.Sequential(nn.Linear(2 * num_radial, d // 2), nn.GELU())
        self.surface_encoder = nn.Sequential(nn.Linear(2 * num_radial, d // 2), nn.GELU())

    def _pool(self, pharmacophores, points, properties, encoder):
        distances = torch.cdist(pharmacophores, points)
        scaled = (distances / self.cutoff).clamp(max=1)
        envelope = (1 + torch.cos(torch.pi * scaled)) * 0.5
        radial = torch.exp(-0.5 * ((distances[..., None] - self.centers) / self.width).square())
        weights = radial * envelope[..., None]

        # Summarize occupancy and mean scalar property in each distance shell.
        mass = weights.sum(dim=1)
        property_sum = (weights * properties[None, :, None]).sum(dim=1)
        features = torch.cat((mass.log1p(), property_sum / mass.clamp_min(1e-8)), dim=-1)
        context = encoder(features.to(encoder[0].weight.dtype))
        return context.masked_fill(~(distances < self.cutoff).any(dim=1, keepdim=True), 0)

    def forward(self, pharmacophores, atoms, charges, surface, electrostatics):
        atom_context = self._pool(pharmacophores, atoms, charges, self.atom_encoder)
        surface_context = self._pool(pharmacophores, surface, electrostatics, self.surface_encoder)
        return torch.cat((atom_context, surface_context), dim=-1)


class LigandAdapter(nn.Module):
    """Encode pharmacophore identity and internal ligand geometry as scalars."""

    def __init__(self, num_pharm_types, d=128, dropout=0.1):
        super().__init__()
        self.d = d
        self.type_embedding = nn.Embedding(num_pharm_types, d)
        self.global_encoder = GlobalLigandEncoder(d=d)
        self.local_encoder = LocalLigandEncoder(d=d)
        self.fusion = nn.Sequential(
            nn.Linear(3 * d + 4, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d),
        )

    def _tensor(self, value, dtype=None):
        weight = self.type_embedding.weight
        return torch.as_tensor(value, device=weight.device, dtype=dtype or weight.dtype)

    def _points(self, value, name):
        if value is None:
            raise ValueError(f"{name} is required")
        points = self._tensor(value)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not torch.isfinite(points).all():
            raise ValueError(f"{name} must have finite shape [N, 3], N > 0")
        return points

    def _values(self, value, count, name):
        if value is None:
            raise ValueError(f"{name} is required")
        values = self._tensor(value).reshape(-1)
        if values.shape != (count,) or not torch.isfinite(values).all():
            raise ValueError(f"{name} must contain {count} finite values")
        return values

    def forward(
        self,
        pharm_types,
        pharm_positions,
        pharm_directions=None,
        surface=None,
        electrostatics=None,
        atom_positions=None,
        partial_charges=None,
        hidden=None,
    ):
        positions = self._points(pharm_positions, "Pharmacophore positions")
        types = self._tensor(pharm_types, dtype=torch.long)
        if types.shape != (len(positions),):
            raise ValueError("Expected one type per pharmacophore")
        if ((types < 0) | (types >= self.type_embedding.num_embeddings)).any():
            raise ValueError("Pharmacophore type outside vocabulary")

        directions = (
            torch.zeros_like(positions)
            if pharm_directions is None
            else self._points(pharm_directions, "Pharmacophore directions")
        )
        if directions.shape != positions.shape:
            raise ValueError("Directions must match positions")

        # Keep geometric normalization in at least float32 for small vectors.
        geometry_dtype = torch.float64 if positions.dtype == torch.float64 else torch.float32
        directions = directions.to(geometry_dtype)
        direction_norm = directions.norm(dim=-1, keepdim=True)
        direction_mask = direction_norm.squeeze(-1) > 1e-8
        directions = directions / direction_norm.clamp_min(1e-8)

        surface = self._points(surface, "Molecular surface")
        atom_positions = self._points(atom_positions, "Atom positions")
        electrostatics = self._values(electrostatics, len(surface), "Electrostatics")
        partial_charges = self._values(partial_charges, len(atom_positions), "Partial charges")

        center = atom_positions.to(geometry_dtype).mean(dim=0, keepdim=True)
        global_embedding = self.global_encoder(
            surface=(surface - center).to(surface.dtype),
            electrostatics=electrostatics,
            atom_positions=(atom_positions - center).to(atom_positions.dtype),
            partial_charges=partial_charges,
        )

        radial = positions - center
        radius = radial.norm(dim=-1, keepdim=True)
        angle_valid = direction_mask[:, None] & (radius > 1e-8)
        # Use an unsigned angle here for all features. The triangle branch
        # retains signed internal angles for features with directed vectors.
        alignment = (directions * (radial / radius.clamp_min(1e-8))).sum(dim=-1, keepdim=True)
        alignment = alignment.abs().clamp_max(1).masked_fill(~angle_valid, 0)
        geometry = torch.cat(
            (radius, alignment, direction_mask[:, None], angle_valid), dim=-1
        ).to(positions.dtype)
        local_context = self.local_encoder(
            radial,
            atom_positions - center,
            partial_charges,
            surface - center,
            electrostatics,
        )
        tokens = self.fusion(
            torch.cat(
                (
                    self.type_embedding(types),
                    global_embedding.expand(len(positions), -1),
                    geometry,
                    local_context,
                ),
                dim=-1,
            )
        )

        return {
            "tokens": tokens,
            "global_embedding": global_embedding,
            "positions": positions,
            "directions": directions.to(positions.dtype),
            "direction_mask": direction_mask,
        }
