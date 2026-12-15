"""Classification, retrieval, and geometry metrics for F2."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from loss.hierarchical_loss import pharmacophore_labels


def binary_metrics(logits, targets, threshold=0.5):
    """Compute micro AP (non-interpolated AUPRC), AUROC, precision and recall.

    All arrays must already have their supervision masks applied.
    Tied scores are grouped at each distinct decision threshold.
    """
    scores = np.asarray(logits).reshape(-1)
    labels = np.asarray(targets).reshape(-1)

    if not len(scores) or scores.shape != labels.shape:
        raise ValueError("Expected nonempty, aligned binary scores and targets")
    if not np.isfinite(scores).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Nonfinite scores or nonbinary targets")
    if not 0 < threshold < 1:
        raise ValueError("The probability threshold must lie in (0, 1)")

    labels = labels.astype(np.int64, copy=False)
    n_positive = int(labels.sum())
    n_negative = len(labels) - n_positive
    logit_threshold = math.log(threshold / (1 - threshold))
    predicted = scores >= logit_threshold
    tp = int(labels[predicted].sum())
    n_predicted = int(predicted.sum())

    result = {
        "precision": tp / n_predicted if n_predicted else None,
        "recall": tp / n_positive if n_positive else None,
        "positives": n_positive,
        "negatives": n_negative,
        "predicted_positives": n_predicted,
        "auprc": None,
        "auroc": None,
        "prevalence": n_positive / len(labels),
        "ap_enrichment": None,
        "f1": 2 * tp / (n_predicted + n_positive) if n_predicted + n_positive else None,
    }

    # With only one represented class there is no meaningful discrimination
    # benchmark, so leave the ranking metrics undefined.
    if not n_positive or not n_negative:
        return result

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    # Include all examples tied at a given score in the same threshold block.
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    true_positive = np.cumsum(sorted_labels, dtype=np.int64)[ends]
    false_positive = (ends + 1) - true_positive

    precision = true_positive / (ends + 1)
    tpr = np.r_[0.0, true_positive / n_positive]
    fpr = np.r_[0.0, false_positive / n_negative]

    # Average precision weights precision at each threshold by the recall gain.
    result["auprc"] = float(np.sum(np.diff(tpr) * precision))
    # The ROC area is the trapezoidal integral across distinct thresholds.
    result["auroc"] = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) * 0.5))
    result["ap_enrichment"] = result["auprc"] / result["prevalence"]
    return result


class EpochMetrics:
    """Collect detached masked predictions and loss values for one epoch."""

    def __init__(self, *, threshold=0.5):
        self.threshold = threshold
        self.loss_sums = {"total": 0.0, "pair": 0.0, "site": 0.0}
        self.predictions = {}
        self.pair_bce_sum = 0.0
        self.pair_count = 0
        self.site_bce_sum = 0.0
        self.site_count = 0
        self.complex_count = 0
        self.alignment_counts = {}

    def update(self, losses, entries, *, site_bce=None, alignment_counts=None):
        """Store CPU arrays so the computation graph is never retained."""
        for name, value in losses.items():
            self.loss_sums[name] = self.loss_sums.get(name, 0.0) + float(value.detach().item())
        self.complex_count += 1
        for name, count in (alignment_counts or {}).items():
            self.alignment_counts[name] = self.alignment_counts.get(name, 0) + count

        count = entries["pair"][1].numel()
        self.pair_count += count
        pair_logits, pair_targets = entries["pair"]
        # Report ordinary micro BCE independently of balanced training loss.
        self.pair_bce_sum += float(F.binary_cross_entropy_with_logits(
            pair_logits.detach(), pair_targets, reduction="sum").item())
        if site_bce is not None:
            self.site_bce_sum += float(site_bce.detach().item())
            self.site_count += 1

        for task, (logits, targets) in entries.items():
            if not targets.numel():
                continue
            score_chunks, label_chunks = self.predictions.setdefault(task, ([], []))
            score_chunks.append(logits.detach().cpu().float().numpy().reshape(-1))
            label_chunks.append(
                targets.detach().cpu().numpy().reshape(-1).astype(np.uint8, copy=False)
            )

    def compute(self):
        if not self.complex_count or not self.predictions:
            raise ValueError("The loader contains no supervised examples")

        metrics = {
            name: total / self.complex_count for name, total in self.loss_sums.items()
        }
        metrics.update(self.alignment_counts)
        # Keep both previous BCE metrics for comparison with baseline runs.
        metrics["pair_micro_bce"] = self.pair_bce_sum / self.pair_count if self.pair_count else None
        if self.site_count:
            metrics["site_bce"] = self.site_bce_sum / self.site_count

        for task, (score_chunks, label_chunks) in self.predictions.items():
            scores = np.concatenate(score_chunks)
            labels = np.concatenate(label_chunks)
            result = binary_metrics(
                scores, labels, threshold=self.threshold,
            )
            # Cosine similarities are ranking scores. Do not report their
            # precision/recall using a probability threshold meant for logits.
            if task == "shared_cosine" or task.startswith(("alignment_", "raw_cosine_")):
                result = {
                    name: result[name] for name in ("auprc", "auroc", "positives", "negatives", "prevalence", "ap_enrichment")
                }
                positive, negative = scores[labels == 1], scores[labels == 0]
                result["positive_mean"] = float(positive.mean()) if len(positive) else None
                result["negative_mean"] = float(negative.mean()) if len(negative) else None
                result["mean_gap"] = (
                    result["positive_mean"] - result["negative_mean"]
                    if len(positive) and len(negative) else None
                )
            metrics.update({f"{task}_{name}": value for name, value in result.items()})

        # Typed projection scores need not have the same scale or ranking
        # between channels. Report equal-weight means of per-type metrics,
        # skipping channels without both a positive and a negative.
        for prefix in ("alignment", "raw_cosine", "pair"):
            typed = [task for task in self.predictions if task.startswith(f"{prefix}_")]
            if not typed:
                continue
            for metric in ("auprc", "auroc"):
                values = [
                    metrics[f"{task}_{metric}"] for task in typed
                    if metrics[f"{task}_{metric}"] is not None
                ]
                metrics[f"{prefix}_macro_{metric}"] = float(np.mean(values)) if values else None
        return metrics


RETRIEVAL_METRICS = ("hits1", "hits5", "recall5", "precision5", "mrr", "macro_ap")


@torch.no_grad()
def retrieval_sums(scores, targets, valid, prefix):
    """Return additive metrics for positive pharmacophore queries.

    Full: all residues compete; unannotated residues are not confirmed negatives.
    Labeled: only valid positive/negative candidates compete.
    AP groups tied scores; top-k/MRR use stable residue-row ordering for ties.
    AP includes positive-only queries (AP=1), so report their counts separately.
    """
    if scores.ndim != 2 or scores.shape != targets.shape or scores.shape != valid.shape:
        raise ValueError("Expected matching [R,P] score, target and mask matrices")
    if valid.dtype != torch.bool or not torch.isfinite(scores).all():
        raise ValueError("Expected Boolean mask and finite scores")
    positive = targets.bool() & valid
    active = positive.any(dim=0)
    scores = scores[:, active].T
    positive = positive[:, active].T
    valid = valid[:, active].T
    n, R = scores.shape
    if not n:
        return {}

    result = {}
    for scope in ("full", "labeled"):
        mask = torch.ones_like(valid) if scope == "full" else valid
        ranking = scores.masked_fill(~mask, -float("inf"))
        order = ranking.argsort(dim=1, descending=True, stable=True)
        retrieved = positive.gather(1, order)
        ordered_scores = ranking.gather(1, order)
        candidates = mask.sum(dim=1)
        total = positive.sum(dim=1)
        k = min(5, R)
        ranks = torch.arange(1, R + 1, device=scores.device).expand(n, -1)
        cumsum = retrieved.long().cumsum(dim=1)
        # For each score tie, AP uses precision at the last member of the tie.
        ends = torch.ones_like(retrieved)
        ends[:, :-1] = ordered_scores[:, :-1] != ordered_scores[:, 1:]
        end_ranks = torch.where(ends, ranks, R)
        end_ranks = end_ranks.flip(1).cummin(dim=1).values.flip(1)
        precisions = cumsum.gather(1, end_ranks - 1).float() / end_ranks
        ap = (precisions * retrieved).sum(dim=1) / total

        first = retrieved.long().argmax(dim=1) + 1
        hits = retrieved[:, :k].sum(dim=1)
        # Consolidate GPU-to-CPU transfers for the query metrics.
        sums = torch.stack([
            retrieved[:, 0].float().sum(),
            retrieved[:, :k].any(dim=1).float().sum(),
            (hits / total).sum(),
            (hits / candidates.clamp_max(k)).sum(),
            first.float().reciprocal().sum(),
            ap.sum(),
            (total == candidates).float().sum(),
        ]).tolist()
        stem = f"{prefix}_{scope}_"
        result[stem + "queries"] = n
        for name, value in zip(RETRIEVAL_METRICS, sums):
            result[stem + name + "_sum"] = value
        result[stem + "positive_only_queries"] = int(sums[-1])
    return result


def finalize_retrieval(metrics):
    """Normalize query sums, not per-complex means."""
    for key in list(metrics):
        if key.endswith("_queries") and key.startswith("pharm_retrieval_") and not key.endswith("_positive_only_queries"):
            prefix = key[:-len("queries")]
            n = metrics[key]
            for metric in RETRIEVAL_METRICS:
                total = metrics.pop(prefix + metric + "_sum", 0.0)
                metrics[prefix + metric] = total / n if n else None
    return metrics


@torch.no_grad()
def geometric_metrics(output, example, options, *, retrieval, retrieval_baselines):
    """Reuse binary metrics and add distance-specific diagnostics."""
    logits = output["pair_logits"]
    device = logits.device
    targets, valid = example["targets"].to(device), example["valid"].to(device)
    pharm_targets, pharm_valid = pharmacophore_labels(example, device)
    site_targets = example["site_targets"].to(device)
    site_valid = example["site_valid"].to(device)
    pd = example["pharm_distances"].to(device)
    pm = example["pharm_dist_valid"].to(device)
    near = pm & (pd < 8)
    scores = output["pharm_site_logits"]
    # The decoder has already max-pooled compatible relation logits [R, P, K] → [R, P].
    # Exclude unsupported pharmacophores from the max if any supported ones exist.
    compatible = output.get("compatible_relations")
    supported = compatible.any(dim=-1) if compatible is not None else None
    residue_scores = (
        scores[:, supported] if supported is not None and supported.any() else scores
    ).amax(dim=-1)  # [R]
    entries = {
        "pair": (logits[valid], targets[valid]),
        "site": (output["site_logits"][site_valid], site_targets[site_valid]),
        "decoder_residue": (residue_scores[site_valid], site_targets[site_valid]),
        "pharm_site": (scores[pharm_valid], pharm_targets[pharm_valid]),
    }
    mask = valid & near.unsqueeze(-1)
    entries["near_typed"] = (logits[mask], targets[mask])
    mask = pharm_valid & near
    entries["near_pharm"] = (scores[mask], pharm_targets[mask])
    for k, name in enumerate(example["interaction_types"]):
        mask = valid[..., k]
        entries[f"pair_{name}"] = (logits[..., k][mask], targets[..., k][mask])
        mask = mask & near
        entries[f"near_{name}"] = (logits[..., k][mask], targets[..., k][mask])

    counts = {}
    for name, key in (("pharm_approach", "pharm_approach_pred"),
                      ("pharm_bound_direction", "pharm_bound_direction_pred")):
        if key in output:
            mask = example[name + "_valid"].to(device) & near
            cosine = F.cosine_similarity(output[key], example[name].to(device), dim=-1)
            if name == "pharm_bound_direction":
                cosine = torch.where(example["pharm_bound_direction_axial"].to(device)[None], cosine.abs(), cosine)
            counts[name + "_angle_sum"] = cosine[mask].clamp(-1, 1).acos().rad2deg().sum().item()
            counts[name + "_angle_count"] = mask.sum().item()
    # The final bin is open-ended. Report an explicitly capped midpoint
    # approximation, not an exact continuous-distance regression metric.
    for task, key, bins in (
        ("site", "site", options["site_bins"]),
        ("pharm", "pharm", options["pharm_bins"]),
    ):
        distance = example[f"{key}_distances"].to(device)
        mask = example[f"{key}_dist_valid"].to(device)
        mask = mask & (distance < 8)
        centers = logits.new_tensor([(a + b) / 2 if math.isfinite(b) else a
                                      for a, b in zip(bins, bins[1:])])
        estimate = output[f"{key}_distance_logits"].softmax(-1) @ centers
        counts[f"{task}_near_distance_abs_sum"] = (estimate[mask] - distance[mask]).abs().sum().item()
        counts[f"{task}_near_distance_count"] = mask.sum().item()

    if retrieval:
        site_d = example["site_distances"].to(device)
        site_m = example["site_dist_valid"].to(device)
        entries["site_proximity"] = (output["site_logits"][site_m], (site_d[site_m] < 8).float())
        if "compatible_relations" in output:
            counts["incompatible_positive_labels"] = (
                (targets == 1) & valid & ~output["compatible_relations"][None]
            ).sum().item()
            counts.update(retrieval_sums(
                logits.amax(-1), pharm_targets, pharm_valid, "pharm_retrieval_unmasked"
            ))
        for stage, rkey, pkey in (
            ("pre", "pre_geometry_residue_tokens", "pre_geometry_pharmacophore_tokens"),
            ("geometry", "geometry_residue_tokens", "geometry_pharmacophore_tokens"),
            ("final", "world_residue_tokens", "world_pharmacophore_tokens"),
        ):
            r, p = output[rkey], output[pkey]
            cosine = F.normalize(r, dim=-1) @ F.normalize(p, dim=-1).T
            mask = pharm_valid & near
            entries[f"raw_cosine_{stage}_near"] = (cosine[mask], pharm_targets[mask])
            counts.update(retrieval_sums(cosine, pharm_targets, pharm_valid,
                                        f"pharm_retrieval_cosine_{stage}"))
            for name, tokens in (("residue", r), ("pharm", p)):
                counts[f"{stage}_{name}_norm_sum"] = tokens.norm(dim=-1).sum().item()
                counts[f"{stage}_{name}_norm_count"] = len(tokens)
        if "latent_geometry_logits" in output:
            entries["latent_geometry"] = (output["latent_geometry_logits"][pm], near[pm].float())
            counts.update(retrieval_sums(
                output["latent_geometry_logits"], pharm_targets, pharm_valid, "pharm_retrieval_latent_geometry"
            ))
        counts.update(retrieval_sums(scores, pharm_targets, pharm_valid, "pharm_retrieval"))
        if retrieval_baselines:
            counts.update(retrieval_sums(
                output["site_logits"][:, None].expand_as(scores), pharm_targets,
                pharm_valid, "pharm_retrieval_site",
            ))
            geometry_score = output["pharm_distance_logits"].softmax(-1)[
                ..., :options["pharm_bins"].index(8)
            ].sum(-1)
            counts.update(retrieval_sums(
                geometry_score, pharm_targets, pharm_valid, "pharm_retrieval_geometry",
            ))
    return entries, counts


@torch.no_grad()
def update_metrics(accumulator, losses, entries, counts):
    # Preserve the previous class-balanced site BCE diagnostic.
    logits, targets = entries["site"]
    site_bce = None
    if targets.numel():
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pos, neg = targets == 1, targets == 0
        site_bce = 0.5 * (bce[pos].mean() + bce[neg].mean()) if pos.any() and neg.any() else bce.mean()
    accumulator.update(losses, entries, site_bce=site_bce, alignment_counts=counts)


def finalize_epoch_metrics(accumulator):
    metrics = finalize_retrieval(accumulator.compute())
    for task in ("site", "pharm"):
        count = metrics.get(f"{task}_near_distance_count", 0)
        if count:
            metrics[f"{task}_near_distance_mae"] = metrics[f"{task}_near_distance_abs_sum"] / count
    for name in ("pharm_approach", "pharm_bound_direction"):
        if metrics.get(name + "_angle_count"):
            metrics[name + "_angle_mae"] = metrics[name + "_angle_sum"] / metrics[name + "_angle_count"]
    for stage in ("pre", "geometry", "final"):
        for modality in ("residue", "pharm"):
            prefix = f"{stage}_{modality}_norm"
            if metrics.get(prefix + "_count"):
                metrics[prefix + "_mean"] = metrics[prefix + "_sum"] / metrics[prefix + "_count"]
    return metrics


def report(metrics):
    fields = (
        ("loss", "total"), ("site CE", "site"), ("pharm CE", "pharm_distogram"),
        ("typed BCE", "pair"), ("rank", "pharm_rank"), ("latent rank", "latent_rank"), ("site MAE", "site_near_distance_mae"),
        ("pharm MAE", "pharm_near_distance_mae"),
        ("approach °", "pharm_approach_angle_mae"), ("direction °", "pharm_bound_direction_angle_mae"), ("site AP", "site_auprc"),
        ("decoder residue AP", "decoder_residue_auprc"),
        ("decoder residue AUROC", "decoder_residue_auroc"),
        ("near AP", "near_pharm_auprc"), ("MRR", "pharm_retrieval_full_mrr"),
        ("R@5", "pharm_retrieval_full_recall5"), ("typed macro AP", "pair_macro_auprc"),
    )
    return " | ".join(f"{label} {metrics[key]:.4f}" if metrics.get(key) is not None
                      else f"{label} n/a" for label, key in fields)
