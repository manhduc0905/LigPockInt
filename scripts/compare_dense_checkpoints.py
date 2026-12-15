"""Compare previous and seven-channel checkpoints on identical V3 labels.

Primary [R,P] and site [R] metrics use the full seven-family labels for both.
Typed metrics use ONLY channels shared by the checkpoints (usually first four).
Never use test results for tuning.
"""
import argparse
import json

import torch
from torch import nn

from dataloader.PairDataset import make_pair_loaders
from utils.interaction_vocab import LEGACY_INTERACTION_TYPES
from models.hierarchical_model import HierarchicalInteractionModel
from run.train_pairs import evaluate
from utils.utils import load_config, project_path


class CommonChannels(nn.Module):
    def __init__(self, model, common):
        super().__init__()
        self.model = model
        self.indices = [model.interaction_types.index(k) for k in common]

    def forward(self, *args, **kwargs):
        output = self.model(*args, **kwargs)
        output["pair_logits"] = output["pair_logits"][..., self.indices]
        return output


def shared_examples(loader, common, all_types):
    indices = [all_types.index(k) for k in common]
    for example in loader:
        # The primary targets still contain ALL observed supported contacts.
        # Only the typed auxiliary labels are restricted to shared channels.
        yield {**example, "targets": example["targets"][..., indices],
               "valid": example["valid"][..., indices], "interaction_types": common}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config_v3_seven.yaml")
    parser.add_argument("--baseline", default="checkpoints/hierarchical_ligand_v2_localization.pt")
    args = parser.parse_args()
    cfg = load_config(project_path(args.config))
    s = cfg["pair"]
    _, _, test, split = make_pair_loaders(cfg)
    paths = {"baseline": args.baseline, "seven": s["checkpoint"]}
    checkpoints = {name: torch.load(project_path(path), map_location="cpu", weights_only=False)
                   for name, path in paths.items()}
    common = tuple(k for k in s["interaction_types"] if all(
        k in c["model_kwargs"].get("interaction_types", LEGACY_INTERACTION_TYPES)
        for c in checkpoints.values()))
    if not common:
        raise ValueError("No shared interaction channels")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"shared_typed_channels": common, "models": {}}
    for name, c in checkpoints.items():
        if c["split"] != split or c["model_class"] != "HierarchicalInteractionModel":
            raise ValueError(f"{name}: split or architecture differs")
        model = HierarchicalInteractionModel(**c["model_kwargs"]).to(device)
        model.load_state_dict(c["model_state_dict"])
        metrics = evaluate(
            CommonChannels(model, common),
            shared_examples(test, common, tuple(s["interaction_types"])),
            site_weight=s["site_weight"], balance_classes=s["site_balance_classes"],
            site_focal_gamma=s["site_focal_gamma"], pharm_site_weight=s["pharm_site_weight"],
            pharm_site_focal_gamma=s["pharm_site_focal_gamma"], interaction_weight=s["interaction_weight"],
            alignment_weight=0.0, threshold=s["metrics_threshold"], retrieval_baselines=False,
        )
        keys = ("pharm_retrieval_full_mrr", "pharm_retrieval_full_recall5",
                "pharm_retrieval_full_hits1", "pharm_retrieval_full_precision5",
                "pharm_retrieval_full_macro_ap", "pharm_retrieval_full_queries",
                "pharm_site_auprc", "pharm_site_auroc", "pharm_site_prevalence",
                "pharm_activity_auprc", "site_auprc", "site_auroc",
                "pair_auprc", "pair_auroc", "pair_prevalence")
        results["models"][name] = {k: metrics.get(k) for k in keys}
        del model
    out = project_path(s["visualization"]["output_dir"]) / "matched_test_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
