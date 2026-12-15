"""Train the geometry-first interaction model from V5 orientation label caches.

    python -m run.train --config configs/config_experiment_e.yaml
    python -m run.train --config configs/config_experiment_e.yaml --visualize-only
"""
import argparse
import json
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from dataloader.PairDataset import PairDataset, make_pair_loader, make_pair_loaders
from utils.interaction_vocab import INTERACTION_TYPES
from utils.utils import P_TYPES, load_config, project_path
from models.hierarchical_model import GeometryFirstInteractionModel
from models.trigonometry import forward_pair_example
from loss.hierarchical_loss import geometry_settings, geometric_objective
from run.metrics import EpochMetrics, finalize_epoch_metrics, geometric_metrics, report, update_metrics
from run.visualization import plot_history_curves, plot_embedding_umaps, write_csv


def compute_loss(model, example, *, geometry, interaction_weight=1.0,
                 pharm_rank_weight=0.25, pharm_rank_temperature=1.0,
                 pharm_rank_hard_negatives=16, pharm_rank_nearby_quota=0,
                 pharm_rank_nearby_cutoff=8.0, retrieval=False,
                 retrieval_baselines=True, latent_geometry_weight=0.0, latent_rank_weight=0.0,
                 approach_weight=0.0, direction_weight=0.0, orientation_cutoff=8.0):
    output = forward_pair_example(model, example, return_embeddings=retrieval)
    losses, counts = geometric_objective(
        output, example, geometry, interaction_weight=interaction_weight,
        pharm_rank_weight=pharm_rank_weight,
        pharm_rank_temperature=pharm_rank_temperature,
        pharm_rank_hard_negatives=pharm_rank_hard_negatives,
        pharm_rank_nearby_quota=0 if retrieval else pharm_rank_nearby_quota,
        pharm_rank_nearby_cutoff=pharm_rank_nearby_cutoff,
        latent_geometry_weight=latent_geometry_weight, latent_rank_weight=latent_rank_weight,
        approach_weight=approach_weight, direction_weight=direction_weight, orientation_cutoff=orientation_cutoff,
    )
    if interaction_weight == pharm_rank_weight == 0:
        # During warmup, do not backpropagate through the chemical decoder.
        losses["total"] = (geometry["site_weight"] * losses["site"]
                           + geometry["pharm_weight"] * losses["pharm_distogram"]
                           + approach_weight * losses["pharm_approach"]
                           + direction_weight * losses["pharm_bound_direction"])
    entries, diagnostics = geometric_metrics(
        output, example, geometry, retrieval=retrieval,
        retrieval_baselines=retrieval_baselines,
    )
    counts.update(diagnostics)
    return losses, entries, counts


def run_epoch(model, loader, *, optimizer=None, threshold=0.5, **loss_options):
    """One forward per complex; same aggregation for training and evaluation."""
    training = optimizer is not None
    model.train(training)
    accumulator = EpochMetrics(threshold=threshold)
    for example in loader:
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            losses, entries, counts = compute_loss(
                model, example, retrieval=not training, **loss_options
            )
            if training:
                losses["total"].backward()
                optimizer.step()
        update_metrics(accumulator, losses, entries, counts)
    return finalize_epoch_metrics(accumulator)


def resolve_device(settings):
    device = settings.get("device", "auto")
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                        if device == "auto" else device)


def model_options(settings, example, geometry):
    options = dict(
        protein_dim=example["protein_embeddings"].shape[-1],
        num_pharm_types=settings.get("num_pharm_types") or len(P_TYPES),
        interaction_types=tuple(settings.get("interaction_types", INTERACTION_TYPES)),
        site_bins=geometry["site_bins"], pharm_bins=geometry["pharm_bins"],
    )
    # Only model constructor options enter a checkpoint.
    for key in ("token_dim", "hidden_dim", "site_hidden_dim", "pair_dropout",
                "site_dropout", "cross_attention", "trigonometry", "representation"):
        if key in settings:
            options[key] = settings[key]
    if settings.get("representation", {}).get("compatible_retrieval") or settings.get("representation", {}).get("orientation_heads"):
        names = example.get("pharm_type_names")
        options["pharm_type_names"] = tuple(P_TYPES if names is None else names)
    return options


def loss_options(settings, geometry):
    return dict(
        geometry=geometry,
        latent_geometry_weight=settings.get("latent_geometry_weight", 0.0),
        latent_rank_weight=settings.get("latent_rank_weight", 0.0),
        approach_weight=settings.get("approach_weight", 0.0),
        direction_weight=settings.get("direction_weight", 0.0),
        orientation_cutoff=settings.get("orientation_cutoff", 8.0),
        interaction_weight=settings.get("interaction_weight", 1.0),
        pharm_rank_weight=settings.get("pharm_rank_weight", 0.25),
        pharm_rank_temperature=settings.get("pharm_rank_temperature", 1.0),
        pharm_rank_hard_negatives=settings.get("pharm_rank_hard_negatives", 16),
        pharm_rank_nearby_quota=settings.get("pharm_rank_nearby_quota", 0),
        pharm_rank_nearby_cutoff=settings.get("pharm_rank_nearby_cutoff", 8.0),
        retrieval_baselines=settings.get("metrics", {}).get("retrieval_baselines", True),
    )


def checkpoint_path(cfg, override=None, pilot=False):
    path = project_path(override or cfg["pair"]["checkpoint"])
    if pilot and override is None:
        path = path.with_name(f"{path.stem}_pilot{path.suffix}")
    return path


def save_checkpoint(path, **payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def json_safe(value):
    """JSON cannot represent infinity; preserve overflow bin boundaries as strings."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "inf" if value == math.inf else "-inf" if value == -math.inf else None
    return value


def visualize_checkpoint(model, cfg, checkpoint, *, split_override=None, output_override=None):
    """Generate UMAPs from the exact split stored with the trained model."""
    settings = cfg["pair"]
    vis = settings.get("visualization", {})
    umap = dict(vis.get("umap", {}))
    split_name = split_override or umap.get("split", "val")
    dataset = PairDataset.from_config(cfg)
    split = checkpoint.get("split")
    if split is not None:
        by_id = {entry[0]: i for i, entry in enumerate(dataset.entries)}
        dataset = Subset(dataset, [by_id[cid] for cid in split[split_name]])
    output = project_path(output_override or vis["output_dir"]) / f"umap_{split_name}"
    plot_embedding_umaps(
        model, dataset, output, umap, seed=umap.get("random_state", settings.get("seed", 42)),
        split=split_name if split is not None else "pilot",
        epoch=checkpoint["epoch"],
    )


def train(cfg, *, pilot=False):
    settings = cfg["pair"]
    torch.manual_seed(settings.get("seed", 42))
    device = resolve_device(settings)
    geometry = geometry_settings(settings.get("geometry"))
    options = loss_options(settings, geometry)
    threshold = settings.get("metrics_threshold", .5)
    schedule = settings["schedule"]

    if pilot:
        train_loader = val_loader = make_pair_loader(cfg)
        split, test_loader = None, None
    else:
        train_loader, val_loader, test_loader, split = make_pair_loaders(cfg)
        print(f"Train {len(train_loader)} | Val {len(val_loader)} | Test {len(test_loader)}")

    model_kwargs = model_options(settings, train_loader.dataset[0], geometry)
    model = GeometryFirstInteractionModel(**model_kwargs).to(device)
    checkpoint = checkpoint_path(cfg, pilot=pilot)
    geometry_checkpoint = checkpoint.with_name(f"{checkpoint.stem}_geometry{checkpoint.suffix}")
    chemistry_checkpoint = checkpoint.with_name(f"{checkpoint.stem}_chemistry{checkpoint.suffix}")
    joint_checkpoint = checkpoint.with_name(f"{checkpoint.stem}_joint{checkpoint.suffix}")
    vis = settings.get("visualization", {})
    output = project_path(vis.get("output_dir") or checkpoint.parent / checkpoint.stem)
    if pilot:
        output = output.with_name(f"{output.name}_pilot")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    if split is not None:
        checkpoint.with_suffix(".split.json").write_text(json.dumps(split, indent=2))

    history = []
    epoch = 0
    stage_results = {}
    if schedule.get("mode") == "joint":
        stages = [("joint", joint_checkpoint)]
    else:
        stages = [("geometry", geometry_checkpoint), ("chemistry", chemistry_checkpoint)]
        if schedule.get("joint", {}).get("epochs", 0) > 0:
            stages.append(("joint", joint_checkpoint))
    for stage, path in stages:
        stage_cfg = schedule[stage]
        model.set_stage(stage, freeze_adapters=stage_cfg.get("freeze_adapters", True))
        stage_options = dict(options)
        if stage == "geometry":
            stage_options.update(interaction_weight=0., pharm_rank_weight=0., latent_geometry_weight=0., latent_rank_weight=0.)
        elif stage == "chemistry":
            # Keep recording geometry losses but exclude them from optimization.
            stage_options["geometry"] = dict(geometry, site_weight=0., pharm_weight=0.)
            stage_options.update(approach_weight=0., direction_weight=0.)

        optimizer_settings = dict(
            learning_rate=stage_cfg.get("learning_rate", 1e-4),
            weight_decay=settings.get("weight_decay", .03),
        )
        if stage == "joint":
            geometry_ids = model.geometry_parameter_ids()
            geo = [p for p in model.parameters() if p.requires_grad and id(p) in geometry_ids]
            chem = [p for p in model.parameters() if p.requires_grad and id(p) not in geometry_ids]
            optimizer_settings.update(
                geometry_learning_rate=stage_cfg.get("geometry_learning_rate", 1e-5),
                chemistry_learning_rate=stage_cfg.get("chemistry_learning_rate", 1e-4),
            )
            groups = [
                {"params": geo, "lr": optimizer_settings["geometry_learning_rate"]},
                {"params": chem, "lr": optimizer_settings["chemistry_learning_rate"]},
            ]
        else:
            groups = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            groups, lr=optimizer_settings["learning_rate"],
            weight_decay=optimizer_settings["weight_decay"],
        )
        criterion = stage_cfg["checkpoint_metric"]
        maximize = stage != "geometry"
        patience = stage_cfg.get("patience", 5)
        best_score, best_epoch, best_local_epoch = None, None, None
        print(f"Stage {stage} | trainable parameters "
              f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} "
              f"| select {criterion}", flush=True)

        for local_epoch in range(1, stage_cfg["epochs"] + 1):
            epoch += 1
            start = time.perf_counter()
            train_metrics = run_epoch(model, train_loader, optimizer=optimizer,
                                      threshold=threshold, **stage_options)
            train_metrics["seconds"] = time.perf_counter() - start
            start = time.perf_counter()
            val_metrics = run_epoch(model, val_loader, threshold=threshold, **stage_options)
            val_metrics["seconds"] = time.perf_counter() - start

            # Numeric stage columns preserve compatibility with history plotting.
            common = dict(epoch=epoch, stage_epoch=local_epoch,
                          geometry_warmup=int(stage == "geometry"), stage_id={"geometry": 1, "chemistry": 2, "joint": 3}[stage])
            history.extend([
                dict(**common, split="train", **train_metrics),
                dict(**common, split="pilot" if pilot else "val", **val_metrics),
            ])
            write_csv(output / "history.csv", history)
            print(f"Epoch {epoch:03d} | {stage} {local_epoch:02d} | train {report(train_metrics)} "
                  f"| validation {report(val_metrics)}", flush=True)

            score = val_metrics.get(criterion)
            if score is not None and math.isfinite(score):
                improved = best_score is None or (score > best_score if maximize else score < best_score)
                if improved:
                    best_score, best_epoch, best_local_epoch = score, epoch, local_epoch
                    save_checkpoint(
                        path, model_state_dict=model.state_dict(),
                        model_class=type(model).__name__, model_kwargs=model_kwargs,
                        interaction_types=model_kwargs["interaction_types"], epoch=epoch,
                        stage=stage, stage_epoch=local_epoch, split=split,
                        site_head="distogram", loss_settings=stage_options,
                        label_policy=settings.get("require_label_policy"),
                        optimizer_settings={"name": "AdamW", **optimizer_settings},
                        checkpoint_metric=criterion, metrics_threshold=threshold,
                        evaluation_metrics=val_metrics,
                    )
            if best_local_epoch is not None and patience and local_epoch - best_local_epoch >= patience:
                break

        if best_epoch is None:
            raise RuntimeError(f"No valid {stage} checkpoint selected")
        # Restore the BEST stage checkpoint, not the last epoch. A new optimizer
        # is created for chemistry after geometry is frozen.
        best = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(best["model_state_dict"])
        stage_results[stage] = dict(checkpoint=str(path), best_epoch=best_epoch,
                                    score=best_score, metric=criterion,
                                    epochs_completed=local_epoch,
                                    evaluation=best["evaluation_metrics"])
        print(f"Best {stage} checkpoint | epoch {best_epoch} | {criterion} {best_score:.4f}")

    # Compare chemical and joint checkpoints on the SAME validation objective.
    # Never replace a stronger chemical checkpoint with a weaker joint model.
    candidates = [stage_results[stage] for stage in ("chemistry", "joint") if stage in stage_results]
    if len({candidate["metric"] for candidate in candidates}) != 1:
        raise ValueError("Checkpoint metrics must match")
    winner = max(candidates, key=lambda row: row["score"])
    best = torch.load(winner["checkpoint"], map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    model.set_stage(best["stage"], freeze_adapters=schedule[best["stage"]].get("freeze_adapters", True))
    save_checkpoint(checkpoint, **best)
    stage_options = best["loss_settings"]
    # Evaluate the selected checkpoint on test once.
    summary = dict(checkpoint=str(checkpoint), best_epoch=best["epoch"],
                   checkpoint_metric=best["checkpoint_metric"],
                   checkpoint_score=winner["score"], selected_stage=best["stage"],
                   metrics_threshold=threshold, pilot=pilot,
                   stages=stage_results, optimizer_settings=best["optimizer_settings"],
                   loss_settings=best["loss_settings"], evaluation=best["evaluation_metrics"])
    if test_loader is not None:
        summary["test"] = run_epoch(model, test_loader, threshold=threshold, **stage_options)
        print(f"Test | {report(summary['test'])}")
    relation_vectors = F.normalize(model.alignment_head.relation_embeddings.detach(), dim=-1)
    summary["relation_cosine"] = {
        "types": list(model.interaction_types),
        "matrix": (relation_vectors @ relation_vectors.T).cpu().tolist(),
    }
    (output / "metrics.json").write_text(json.dumps(json_safe(summary), indent=2))

    if vis.get("training_curves", True):
        plot_history_curves(history, output, best["epoch"], threshold=threshold)
    if vis.get("umap", {}).get("enabled"):
        visualize_checkpoint(model, cfg, best, output_override=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--visualize-only", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--split-file", help="JSON file with fixed train, val, and test complex IDs.")
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    cfg = load_config(project_path(args.config))
    if args.split_file:
        cfg["pair"]["split_file"] = args.split_file
    # Current pipeline requires dense V5 geometry and orientation supervision.
    cfg["pair"].update(require_geometry_labels=True, require_dense_labels=True,
                       require_orientation_labels=cfg["pair"].get("representation", {}).get("orientation_heads", False) or cfg["pair"].get("trigonometry", {}).get("protein_orientation", False),
                       interaction_types=cfg["pair"].get("interaction_types", INTERACTION_TYPES))
    pilot = args.pilot or cfg.get("training", {}).get("pilot", False)
    if args.split_file and (pilot or args.visualize_only):
        parser.error("--split-file applies to non-pilot training. Visualization uses the checkpoint split.")
    if args.visualize_only:
        checkpoint = torch.load(checkpoint_path(cfg, args.checkpoint, pilot),
                                map_location=resolve_device(cfg["pair"]), weights_only=False)
        model = GeometryFirstInteractionModel(**checkpoint["model_kwargs"]).to(resolve_device(cfg["pair"]))
        model.load_state_dict(checkpoint["model_state_dict"])
        visualize_checkpoint(model, cfg, checkpoint, split_override=args.split,
                             output_override=args.output_dir)
    else:
        train(cfg, pilot=pilot)


if __name__ == "__main__":
    main()
