"""Masked multi-positive residue retrieval on FINAL pharmacophore logits.

Adapted from Sohn's multi-class N-pair loss (NeurIPS 2016).
Each ligand pharmacophore is a query; its valid protein residues are
candidates. Multiple mapped contacts are all positive, never competitors.
"""

import math

import torch
import torch.nn.functional as F


def validate_pharm_rank_options(*, temperature=1.0, hard_negatives=16):
    """Temperature is in logit units; 0 hard negatives means use all negatives."""
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("pharm_rank_temperature must be finite and positive")
    if type(hard_negatives) is not int or hard_negatives < 0:
        raise ValueError("pharm_rank_hard_negatives must be a nonnegative integer")


def masked_pharm_ranking_loss(
    logits, targets, valid, *, temperature=1.0, hard_negatives=16, nearby=None, nearby_quota=0,
):
    """Return (loss, counts) for pharmacophore-to-residue retrieval.

    Inputs are [R, P] final localization logits, binary targets and a
    Boolean supervision mask. For each eligible pharmacophore p and each
    known positive residue i, compute

        T * log(1 + sum_j exp((score[j,p] - score[i,p]) / T))

    over known negative residues j (optionally the highest-scoring N).
    Average over positive residues within a query, then over queries.
    Queries without both classes receive no ranking supervision. Their
    valid entries still contribute the separate classification objective.
    """
    validate_pharm_rank_options(temperature=temperature, hard_negatives=hard_negatives)
    if logits.ndim != 2 or targets.shape != logits.shape or valid.shape != logits.shape:
        raise ValueError("Ranking expects matching [R, P] logits, targets and masks")
    if not logits.is_floating_point() or valid.dtype != torch.bool:
        raise ValueError("Expected floating logits and Boolean validity mask")

    targets = targets.to(device=logits.device)
    valid = valid.to(device=logits.device)
    if not (((targets == 0) | (targets == 1)) | ~valid).all():
        raise ValueError("Valid retrieval targets must be binary")

    # Each ROW is now an independent pharmacophore query to protein residues.
    # Unknown entries are excluded from BOTH the positive and negative sets.
    positive = ((targets == 1) & valid).T
    negative = ((targets == 0) & valid).T
    active = positive.any(dim=1)
    eligible = active & negative.any(dim=1)

    # Use float32 for reduced precision logits (stable logsumexp/softplus),
    # while preserving float64 in numerical tests and double-precision models.
    scores = logits.T
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()

    # Filter before logsumexp: an all-masked negative row would otherwise
    # have logsumexp(-inf, ...) = -inf and can produce NaN gradients.
    scores = scores[eligible]
    positive = positive[eligible]
    negative = negative[eligible]

    if nearby is not None:
        nearby_negative = negative & nearby.to(device=logits.device).T[eligible]

    if hard_negatives:
        # Cap the number of negatives independently for each pharmacophore.
        # Mask out positives and unknowns BEFORE selecting the top scores.
        # Any padding in topk is -inf and contributes zero to logsumexp.
        n = min(hard_negatives, logits.shape[0])
        candidates = scores.masked_fill(~negative, -float("inf"))
        if nearby is not None and nearby_quota > 0:
            reserved_scores, indices = candidates.masked_fill(
                ~nearby_negative, -float("inf")
            ).topk(min(nearby_quota, n), dim=1)
            chosen = reserved_scores.isfinite()
            reserved = torch.zeros_like(negative).scatter_(1, indices, chosen)
            remaining = candidates.masked_fill(reserved, -float("inf")).topk(n, dim=1).values
            slots = torch.arange(n, device=scores.device)
            remaining = remaining.masked_fill(
                slots >= n - chosen.sum(dim=1, keepdim=True), -float("inf")
            )
            negatives = torch.cat((reserved_scores, remaining), dim=1)
        else:
            negatives = candidates.topk(n, dim=1).values
        negative_counts = negative.sum(dim=1).clamp_max(n)
    else:
        negatives = scores.masked_fill(~negative, -float("inf"))
        negative_counts = negative.sum(dim=1)

    # Only eligible queries have positive and negative candidates.
    positive_counts = positive.sum(dim=1)
    totals = torch.stack((
        active.sum(), eligible.sum(), positive_counts.sum(),
        negative_counts.sum(), (positive_counts * negative_counts).sum(),
    )).tolist()
    counts = dict(zip((
        "pharm_rank_active_queries", "pharm_rank_queries",
        "pharm_rank_positives", "pharm_rank_negatives",
        "pharm_rank_comparisons",
    ), totals))

    if nearby is not None:
        counts["pharm_rank_queries_with_nearby_negatives"] = nearby_negative.any(dim=1).sum().item()

    if not scores.shape[0]:
        # Keep the loss differentiable even for a complex with no valid
        # comparisons. Empty summation avoids touching unknown logits.
        return logits.reshape(-1)[:0].sum(), counts

    # Compute ONE logsumexp per query, rather than materializing all
    # positive-negative comparisons [P,R,R]. Only positives contribute.
    # Shift each query by its maximum negative for better numerical stability.
    ref = negatives.amax(dim=1, keepdim=True).detach()
    log_negative_mass = torch.logsumexp((negatives - ref) / temperature, dim=1)
    # Replace non-positive scores with the reference before computing losses
    # to avoid spurious very large terms from masked-out candidate rows.
    positive_scores = torch.where(positive, scores, ref)
    per_positive = temperature * F.softplus(
        log_negative_mass[:, None] - (positive_scores - ref) / temperature
    )

    # All known positives are trained; equal weight per eligible query
    # avoids complexes with many contacts dominating a single query.
    query_losses = torch.where(positive, per_positive, 0.0).sum(dim=1) / positive_counts
    return query_losses.mean(), counts
