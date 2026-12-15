"""Regenerate separate and joint UMAP plots from an existing pair checkpoint.

Run from the project root:
    python -m scripts.visualize_pair_checkpoint --config configs/config.yaml
"""

import argparse

import torch
from torch.utils.data import Subset

from dataloader.PairDataset import PairDataset
from utils.interaction_vocab import INTERACTION_TYPES
# Import through the existing trainer so this also works when the
# visualization module is named run/visualization.py in the project.
from run.train_pairs import (
    PairInteractionModel,
    PairSiteInteractionModel,
    plot_embedding_umaps,
    validate_visualization,
)
from models.hierarchical_model import HierarchicalInteractionModel
from utils.utils import load_config, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", help="Override the checkpoint in pair.checkpoint")
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--complex-id", help="Restrict the joint view to one complex in the split")
    parser.add_argument(
        "--alignment-type", choices=("adapter", *INTERACTION_TYPES),
        help="Visualize one learned interaction space, or adapter for the original token space",
    )
    parser.add_argument("--output-dir", help="Override the diagnostics directory")
    parser.add_argument("--device", help="Override pair.device, e.g. cpu")
    args = parser.parse_args()

    cfg = load_config(project_path(args.config))
    pair = cfg["pair"]
    checkpoint = project_path(args.checkpoint or pair["checkpoint"])

    if args.checkpoint is None and cfg.get("training", {}).get("pilot", False):
        checkpoint = checkpoint.with_name(f"{checkpoint.stem}_pilot{checkpoint.suffix}")

    device = args.device or pair.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Use only the model and split recorded in the selected checkpoint.
    best = torch.load(checkpoint, map_location=device, weights_only=False)
    model_classes = {
        "PairInteractionModel": PairInteractionModel,
        "PairSiteInteractionModel": PairSiteInteractionModel,
        "HierarchicalInteractionModel": HierarchicalInteractionModel,
    }
    model_class = model_classes[best["model_class"]]
    model = model_class(**best["model_kwargs"]).to(device)
    model.load_state_dict(best["model_state_dict"])
    model.eval()

    vis = pair.get("visualization", {})
    umap_settings = dict(vis.get("umap", {}))
    split_name = args.split or umap_settings.get("split", "val")
    joint = dict(umap_settings.get("joint", {}))
    joint["enabled"] = True
    if args.complex_id is not None:
        joint["complex_id"] = args.complex_id
    if args.alignment_type is not None:
        joint["alignment_type"] = (
            None if args.alignment_type == "adapter" else args.alignment_type
        )
    umap_settings.update(enabled=True, split=split_name, joint=joint)

    split = best.get("split")
    pilot = split is None
    validate_visualization(
        {"training_curves": False, "umap": umap_settings},
        pilot=pilot, dedicated_head=issubclass(model_class, PairSiteInteractionModel),
        alignment_enabled=getattr(model, "alignment_head", None) is not None,
    )

    dataset = PairDataset.from_config(cfg)
    if pilot:
        if len(dataset) != 1:
            raise ValueError("Pilot visualization expects the original one-complex label directory")
    else:
        by_id = {entry[0]: i for i, entry in enumerate(dataset.entries)}
        missing = set(split[split_name]) - set(by_id)
        if missing:
            raise ValueError(f"Checkpoint split IDs missing from the configured dataset: {sorted(missing)}")
        dataset = Subset(dataset, [by_id[cid] for cid in split[split_name]])

    output_dir = (
        project_path(args.output_dir)
        if args.output_dir
        else project_path(vis.get("output_dir") or checkpoint.parent / f"{checkpoint.stem}_diagnostics")
        / f"umap_{split_name}"
    )
    plot_embedding_umaps(
        model, dataset, output_dir, umap_settings,
        seed=umap_settings.get("random_state", pair.get("seed", 42)),
        split="pilot training complex" if pilot else split_name,
        epoch=best["epoch"],
    )
    print(f"Saved checkpoint visualizations to {output_dir}")


if __name__ == "__main__":
    main()
