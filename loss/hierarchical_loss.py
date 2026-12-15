"""Derive conservative pharmacophore-level labels without rewriting caches."""

import math
import torch
import torch.nn.functional as F
from loss.pharm_ranking_loss import masked_pharm_ranking_loss
from models.orientation_distribution import orientation_loss


def build_pharm_site_labels(targets, valid, site_targets, site_valid):
    """Collapse verified typed positives; use reliable outside-pocket negatives.

    A typed negative does NOT establish absence of all interaction types.
    Only pharmacophores with at least one mapped contact are supervised as
    retrieval queries; other columns remain unknown.
    """
    positive = ((targets == 1) & valid).any(dim=-1)  # [R,P]
    outside = site_valid & (site_targets == 0)       # [R]
    if (positive.any(dim=1) & outside).any():
        raise ValueError("Mapped positive contradicts outside-pocket label")
    active = positive.any(dim=0)                     # [P]
    negative = outside[:, None] & active[None, :] & ~positive
    return positive.float(), positive | negative


def pharmacophore_labels(example, device):
    """Use explicit v3 supervision; keep v2 behavior for old checkpoints."""
    if "pharm_targets" in example:
        return example["pharm_targets"].to(device), example["pharm_valid"].to(device)
    return build_pharm_site_labels(
        example["targets"].to(device), example["valid"].to(device),
        example["site_targets"].to(device), example["site_valid"].to(device),
    )


# V4 geometric supervision. Keep it beside the existing label utilities rather
# than adding another loss module for each level.
def geometry_settings(config=None):
    options = dict(
        site_bins=[0, 4, 6, 8, 12, math.inf],
        pharm_bins=[0, 3, 4, 5, 6, 8, 12, 20, math.inf],
        site_sigma=0.8, pharm_sigma=0.5,
        distance_regions=[0, 6, 12, math.inf],
        region_weights=[0.5, 0.3, 0.2],
        site_weight=0.2, pharm_weight=0.5,
    )
    unknown = set(config or {}) - set(options)
    if unknown:
        raise ValueError(f"Unknown geometry settings: {unknown}")
    options.update(config or {})
    for key in ("site_bins", "pharm_bins", "distance_regions"):
        edges = options[key]
        if edges[0] != 0 or edges[-1] != math.inf or any(
            not a < b for a, b in zip(edges, edges[1:])
        ):
            raise ValueError(f"Invalid geometry.{key}")
    if 8 not in options["site_bins"] or 8 not in options["pharm_bins"]:
        raise ValueError("Distance bins must contain the 8 Å evaluation boundary")
    if len(options["region_weights"]) != len(options["distance_regions"]) - 1 or (
        min(options["region_weights"]) <= 0
    ):
        raise ValueError("Expected positive weights for each distance region")
    if min(options["site_sigma"], options["pharm_sigma"]) <= 0:
        raise ValueError("Gaussian smoothing must be positive")
    if min(options["site_weight"], options["pharm_weight"]) < 0:
        raise ValueError("Geometry loss weights must be nonnegative")
    return options


def soft_distance_targets(distances, bins, sigma):
    """Gaussian bin mass, truncated to nonnegative physical distances."""
    edges = distances.new_tensor(bins)
    cdf = torch.special.ndtr((edges - distances[..., None]) / sigma)
    mass = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0)
    return mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def region_mean(values, distances, regions, weights):
    """Balance distance regions without oversampling or discarding pairs."""
    weighted = values.new_zeros(())
    normalizer = values.new_zeros(())
    for lower, upper, weight in zip(regions, regions[1:], weights):
        mask = (distances >= lower) & (distances < upper)
        count = mask.sum()
        weighted = weighted + weight * (values * mask).sum() / count.clamp_min(1)
        normalizer = normalizer + weight * (count > 0)
    return weighted / normalizer.clamp_min(1e-8)


def distogram_loss(logits, distances, valid, bins, sigma, options):
    """Use only valid geometry, independent of PLIP masks."""
    scores = logits[valid].float()
    d = distances[valid].float()
    targets = soft_distance_targets(d, bins, sigma)
    ce = -(targets * F.log_softmax(scores, dim=-1)).sum(dim=-1)
    return region_mean(ce, d, options["distance_regions"], options["region_weights"])


def chemical_loss(logits, targets, valid, distances, distance_valid, options):
    """Keep every positive; balance known negatives across distance regions.

    Missing geometric labels never remove reliable chemical supervision.
    Average positive and negative losses equally when both are present.
    """
    scores = logits[valid].float()
    labels = targets[valid].float()
    losses = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
    positive = labels == 1
    negative = labels == 0
    d = distances[..., None].expand_as(targets)[valid]
    measured = distance_valid[..., None].expand_as(valid)[valid]
    known = negative & measured
    unknown = negative & ~measured
    pos_count = positive.sum()
    neg_count = negative.sum()
    known_count = known.sum()
    unknown_count = unknown.sum()
    pos_mean = (losses * positive).sum() / pos_count.clamp_min(1)
    neg_geom = region_mean(losses[known], d[known], options["distance_regions"],
                           options["region_weights"])
    neg_unknown = (losses * unknown).sum() / unknown_count.clamp_min(1)
    neg_mean = (neg_geom * known_count + neg_unknown * unknown_count) / neg_count.clamp_min(1)
    return (pos_mean + neg_mean) / ((pos_count > 0).float() + (neg_count > 0).float()).clamp_min(1)


def geometric_objective(output, example, options, *, interaction_weight,
                        pharm_rank_weight, pharm_rank_temperature, pharm_rank_hard_negatives,
                        pharm_rank_nearby_quota=0, pharm_rank_nearby_cutoff=8.0,
                        latent_geometry_weight=0.0, latent_rank_weight=0.0, approach_weight=0.0, direction_weight=0.0, orientation_cutoff=8.0):
    """Combine distinct geometry and chemistry supervision in one forward."""
    logits = output["pair_logits"]
    device = logits.device
    y, valid = example["targets"].to(device), example["valid"].to(device)
    sd, sm = (example[k].to(device) for k in ("site_distances", "site_dist_valid"))
    pd, pm = (example[k].to(device) for k in ("pharm_distances", "pharm_dist_valid"))
    
    site = distogram_loss(output["site_distance_logits"], sd, sm,
                          options["site_bins"], options["site_sigma"], options)
    pharm = distogram_loss(output["pharm_distance_logits"], pd, pm,
                           options["pharm_bins"], options["pharm_sigma"], options)

    # Compute the existing class- and distance-balanced BCE per relation.
    # Shapes: logits, y, valid [R, P, K]; pd, pm [R, P].
    relation_losses = [
        chemical_loss(
            logits[..., k:k + 1],
            y[..., k:k + 1],
            valid[..., k:k + 1],
            pd,
            pm,
            options,
        )
        for k in range(logits.size(-1))
        if valid[..., k].any()
    ]
    # Average across supervised relations. Keep a differentiable zero
    # when this complex has no valid typed entries.
    pair = (
        torch.stack(relation_losses).mean()
        if relation_losses
        else logits.reshape(-1)[:0].sum()
    )
    
    targets, mask = pharmacophore_labels(example, device)
    rank, counts = masked_pharm_ranking_loss(
        output["pharm_site_logits"], targets, mask,
        temperature=pharm_rank_temperature, hard_negatives=pharm_rank_hard_negatives,
        nearby=pm & (pd < pharm_rank_nearby_cutoff), nearby_quota=pharm_rank_nearby_quota,
    )
    latent_geometry = logits.new_zeros(())
    if latent_geometry_weight:
        # Soft probability of proximity, independent of the PLIP labels.
        d = pd[pm].float()
        target = torch.special.ndtr((8.0 - d) / options["pharm_sigma"])
        error = F.binary_cross_entropy_with_logits(
            output["latent_geometry_logits"][pm].float(), target, reduction="none"
        )
        latent_geometry = region_mean(error, d, options["distance_regions"], options["region_weights"])
    latent_rank = logits.new_zeros(())
    if latent_rank_weight:
        latent_rank, _ = masked_pharm_ranking_loss(
            10.0 * output["shared_alignment_scores"], targets, mask,
            temperature=pharm_rank_temperature, hard_negatives=pharm_rank_hard_negatives,
        )
    orientation_losses = {}
    for name in ("pharm_approach", "pharm_bound_direction"):
        predkey = name + "_pred"
        if predkey in output:
            mask = example[name + "_valid"].to(device) & pm & (pd < orientation_cutoff)
            target = example[name].to(device)
            axial = None
            if name == "pharm_bound_direction":
                axial = example["pharm_bound_direction_axial"].to(device)[None].expand_as(mask)
            if name + "_logits" in output:
                orientation_losses[name] = orientation_loss(
                    output[name + "_logits"], target, mask, output["orientation_centers"], axial=axial
                )
            else:
                cosine = F.cosine_similarity(output[predkey], target, dim=-1)
                if axial is not None:
                    cosine = torch.where(axial, cosine.abs(), cosine)
                orientation_losses[name] = (1 - cosine[mask]).sum() / mask.sum().clamp_min(1)
        else:
            orientation_losses[name] = logits.new_zeros(())
    geometry_loss = (
        options["site_weight"] * site + options["pharm_weight"] * pharm
        + approach_weight * orientation_losses["pharm_approach"]
        + direction_weight * orientation_losses["pharm_bound_direction"]
        + latent_geometry_weight * latent_geometry
    )
    chemistry_loss = interaction_weight * pair
    retrieval_loss = pharm_rank_weight * rank + latent_rank_weight * latent_rank
    total = geometry_loss + chemistry_loss + retrieval_loss
    return dict(total=total, pair=pair, site=site, pharm_distogram=pharm,
                pharm_rank=rank, latent_rank=latent_rank, latent_geometry=latent_geometry, **orientation_losses), counts
