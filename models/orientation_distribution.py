"""Categorical orientations in a residue-local frame."""
import math

import torch
import torch.nn.functional as F


def spherical_bins(count):
    """Approximately equal-area, deterministic Fibonacci sphere centers."""
    index = torch.arange(count // 2, dtype=torch.float32)
    z = (index + 0.5) / (count // 2)
    azimuth = index * (math.pi * (3 - math.sqrt(5)))
    radius = (1 - z.square()).sqrt()
    hemisphere = torch.stack((radius * azimuth.cos(), radius * azimuth.sin(), z), dim=-1)
    return torch.cat((hemisphere, -hemisphere), dim=0)


def orientation_loss(logits, target, mask, centers, *, axial=None, temperature=0.08):
    """Cross-entropy with smooth angular targets; axial targets ignore sign."""
    scores = logits[mask].float()
    similarity = F.normalize(target[mask].float(), dim=-1) @ centers.float().T
    if axial is not None:
        similarity = torch.where(axial[mask][:, None], similarity.abs(), similarity)
    probabilities = (similarity / temperature).softmax(dim=-1)
    return -(probabilities * scores.log_softmax(dim=-1)).sum() / mask.sum().clamp_min(1)


def orientation_context(approach_logits, direction_logits, centers, axial, directional):
    """Use differentiable moments for fusion and modal bins for angle metrics."""
    # [48, 3]: 48 = nums of bins
    # List of possible arrows
    centers = centers.to(device=approach_logits.device, dtype=torch.float32)
    # [R, P, 48]: Probability where the centroid of the pharmacophore lies
    approach_probs = approach_logits.float().softmax(dim=-1)
    # [R, P, 48]: Probability how the bound feature is oriented in the residue's frame
    direction_probs = direction_logits.float().softmax(dim=-1)

    row, col = torch.triu_indices(3, 3, device=centers.device)
    axis_bins = centers[:, row] * centers[:, col]
    # [R, P, 3]
    approach = approach_probs @ centers
    # orientation arrow for a supported signed feature such as 
    # donor or halogen. Non-vectorized pharmacophore such as
    # aromatic receives a zero vector
    mean_direction = direction_probs @ centers              # [R, P, 3]
    use_signed = (~axial & directional)[None, :, None]       # [1, P, 1]
    signed = mean_direction * use_signed                     # [R, P, 3]
    # [48, 6]:
    # 6 values are xx, xy, xz, yy, yz, zz
    axis = (direction_probs @ axis_bins) * axial[None, :, None]
    context = torch.cat((approach, signed, axis), dim=-1)

    with torch.no_grad():
        # Opposite centers are paired by construction.
        axis_probs = direction_probs + direction_probs.roll(centers.shape[0] // 2, dims=-1)
        mode_probs = torch.where(axial[None, :, None], axis_probs, direction_probs)
        approach_mode = centers[approach_probs.argmax(dim=-1)]
        direction_mode = centers[mode_probs.argmax(dim=-1)]
    return context.to(approach_logits.dtype), approach_mode, direction_mode
