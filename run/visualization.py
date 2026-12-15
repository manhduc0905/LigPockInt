"""Persist training metrics and visualize learned residue/pharmacophore tokens."""

import csv
import logging
from collections import Counter
from types import SimpleNamespace

import numpy as np

logger = logging.getLogger(__name__)


def _joint_settings(settings):
    return settings.get("joint", {})


def _pyplot():
    """Use a noninteractive backend suitable for a headless HPC job."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Plotting requires matplotlib in the training environment") from exc
    return plt


def _umap_class():
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError("UMAP visualization requires the umap-learn package") from exc
    return UMAP


def write_csv(path, rows, *, fieldnames=None):
    """Write a complete CSV atomically, retaining blank cells for undefined metrics."""
    if not rows and fieldnames is None:
        return
    fields = list(fieldnames) if fieldnames is not None else list(rows[0])
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _plot_series(ax, history, key, best_epoch, *, bounded=False):
    for split, color, label in (
        ("train", "#2574A9", "Train (online)"),
        ("val", "#E07A30", "Validation"),
        ("pilot", "#E07A30", "Pilot evaluation"),
    ):
        rows = [row for row in history if row["split"] == split and key in row]
        if not rows:
            continue
        values = [
            float("nan") if row[key] is None else row[key]
            for row in rows
        ]
        ax.plot([row["epoch"] for row in rows], values, color=color, linewidth=1.7, label=label)
    warmup = [row["epoch"] for row in history if row.get("geometry_warmup")]
    if warmup:
        ax.axvspan(0.5, max(warmup)+0.5, color="#8494aa", alpha=0.12, label="Geometry warmup")
    ax.axvline(best_epoch, color="#555555", linestyle="--", linewidth=1, label="Best epoch")
    if bounded:
        ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.18)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_training_curves(history, output_dir, best_epoch, *, threshold=0.5):
    """Save separate metric and loss curves after selecting the checkpoint."""
    plt = _pyplot()
    output_dir.mkdir(parents=True, exist_ok=True)
    geometric = any("pharm_distogram" in row for row in history)
    tasks = ["pair"]
    if any("site_auprc" in row for row in history):
        tasks.append("site")
    if any("pharm_site_auprc" in row for row in history):
        tasks.append("pharm_site")
    if geometric:
        tasks.extend(task for task in ("near_pharm", "near_typed")
                     if any(f"{task}_auprc" in row for row in history))
    metric_titles = (
        ("auprc", "AUPRC (average precision)"),
        ("auroc", "AUROC"),
        ("precision", f"Precision at {threshold:g}"),
        ("recall", f"Recall at {threshold:g}"),
    )
    fig, axes = plt.subplots(
        len(tasks), len(metric_titles),
        figsize=(15, 3.45 * len(tasks) + 0.6),
        squeeze=False, constrained_layout=True,
    )
    for row_index, task in enumerate(tasks):
        for col_index, (metric, title) in enumerate(metric_titles):
            ax = axes[row_index, col_index]
            _plot_series(ax, history, f"{task}_{metric}", best_epoch, bounded=True)
            if metric == "auroc":
                ax.axhline(0.5, linestyle=":", linewidth=1, color="#999999")
            elif metric == "auprc":
                evaluation = [
                    row for row in history
                    if row["split"] in {"val", "pilot"} and f"{task}_positives" in row
                ]
                if evaluation:
                    positive = evaluation[0][f"{task}_positives"]
                    negative = evaluation[0][f"{task}_negatives"]
                    ax.axhline(
                        positive / (positive + negative),
                        linestyle=":", linewidth=1, color="#999999",
                        label="Eval. prevalence",
                    )
            ax.set_title(f"{task.capitalize()} — {title}", fontsize=10)
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle("Masked interaction prediction metrics")
    fig.savefig(output_dir / "training_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    components = [
        ("total", "Combined objective"),
        ("pair", "Typed chemical BCE"),
        ("site", "Site distogram CE"),
        ("pharm_distogram", "Pharmacophore distogram CE"),
        ("pharm_rank", "Pharmacophore retrieval loss"),
    ]
    fig, axes = plt.subplots(1, len(components), figsize=(4.2 * len(components), 3.9),
                             squeeze=False, constrained_layout=True)
    for ax, (key, title) in zip(axes[0], components):
        _plot_series(ax, history, key, best_epoch)
        ax.set_title(title)
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle("Training and evaluation loss")
    fig.savefig(output_dir / "training_losses.png", dpi=180, bbox_inches="tight")
    plt.close(fig)



class EmbeddingSample:
    """A bounded uniform sample across complexes, using random priorities."""

    def __init__(self, max_points, seed):
        self.max_points = max_points
        self.rng = np.random.default_rng(seed)
        self.keys = np.empty(0)
        self.vectors = None
        self.rows = []
        self.seen = 0

    def add(self, vectors, rows):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(rows):
            raise ValueError("Embedding rows and metadata must align")
        if not np.isfinite(vectors).all():
            raise ValueError("Nonfinite learned embeddings")
        if not len(vectors):
            return
        self.seen += len(vectors)

        keys = self.rng.random(len(vectors))
        if len(self.keys) == self.max_points:
            # No need to copy points whose priority cannot enter the reservoir.
            indices = np.flatnonzero(keys > self.keys.min())
            keys, vectors = keys[indices], vectors[indices]
            rows = [rows[int(i)] for i in indices]
            if not len(keys):
                return

        if self.vectors is None:
            combined = vectors
        else:
            combined = np.concatenate((self.vectors, vectors), axis=0)
        keys = np.concatenate((self.keys, keys))
        rows = self.rows + rows

        if len(keys) > self.max_points:
            keep = np.argpartition(keys, -self.max_points)[-self.max_points:]
            # Keep metadata and vectors in exactly the same order.
            keep = np.sort(keep)
            keys, combined = keys[keep], combined[keep]
            rows = [rows[int(i)] for i in keep]

        self.keys, self.vectors, self.rows = keys, combined, rows


def _numpy(tensor):
    return tensor.detach().cpu().numpy()


def _residue_metadata(example, scores):
    R = len(scores)
    residue_ids = example.get("residue_ids")
    if residue_ids is not None and len(residue_ids) != R:
        raise ValueError("Residue metadata and site embeddings disagree")

    targets = example.get("site_targets")
    valid = example.get("site_valid")
    if targets is not None and valid is not None:
        targets, valid = _numpy(targets), _numpy(valid)
        if targets.shape != (R,) or valid.shape != (R,):
            raise ValueError("Site labels and representations disagree")

    distances = example.get("site_distances")
    distance_valid = example.get("site_dist_valid")
    if distances is not None and distance_valid is not None:
        distances, distance_valid = _numpy(distances), _numpy(distance_valid)
    rows = []
    for i, score in enumerate(scores):
        r = {} if residue_ids is None else residue_ids[i]
        category = "unlabeled"
        if targets is not None and valid is not None:
            category = "masked"
            if valid[i]:
                category = "interacting" if targets[i] == 1 else (
                    "non-interacting" if "pharm_targets" in example else "outside-pocket"
                )

        rows.append({
            "complex_id": example["complex_id"],
            "residue_row": i,
            "chain_id": r.get("chain_id", ""),
            "residue_number": r.get("residue_number", ""),
            "insertion_code": r.get("insertion_code", ""),
            "residue_name": r.get("residue_name", ""),
            "site_label": category,
            "site_score": float(score),
            "observed_proximity": (
                "within 8 Å" if distances[i] < 8 else "beyond 8 Å"
            ) if distances is not None and distance_valid is not None and distance_valid[i] else "masked",
        })
    return rows


def _pharmacophore_metadata(example, n_features):
    types = _numpy(example["ligand_features"]["pharm_types"])
    if types.shape != (n_features,):
        raise ValueError("Pharmacophore types and token rows disagree")
    names = example.get("pharm_type_names")

    rows = []
    for i, value in enumerate(types):
        type_id = int(value)
        # The ordered vocabulary must come from the cache. Fall back to a
        # numeric label if an earlier cache omitted the vocabulary.
        name = f"type {type_id}"
        if names is not None and 0 <= type_id < len(names):
            name = str(names[type_id])
        rows.append({
            "complex_id": example["complex_id"],
            "feature_row": i,
            "type_id": type_id,
            "pharmacophore_type": name,
        })
    return rows


def _project(sample, settings, seed):
    if sample.vectors is None or len(sample.rows) < 3:
        logger.warning("UMAP requires at least three points; skipping this plot")
        return None
    coordinates = _umap_class()(
        n_components=2,
        n_neighbors=min(settings.get("n_neighbors", 15), len(sample.rows) - 1),
        min_dist=float(settings.get("min_dist", 0.1)),
        metric=settings.get("metric", "cosine"),
        random_state=seed,
        init="random",  # Avoid spectral initialization failures on tiny pilots.
        n_jobs=1,
    ).fit_transform(sample.vectors)
    if coordinates.shape != (len(sample.rows), 2) or not np.isfinite(coordinates).all():
        raise ValueError("UMAP did not produce a finite 2D coordinate per sampled token")
    return coordinates


def _save_projection(sample, coordinates, path):
    rows = [
        {**row, "umap_1": float(x), "umap_2": float(y)}
        for row, (x, y) in zip(sample.rows, coordinates)
    ]
    write_csv(path, rows)


def _categorical_scatter(ax, coordinates, labels, colors, order):
    labels = np.asarray(labels)
    counts = Counter(labels)
    for category in order:
        selected = labels == category
        if selected.any():
            ax.scatter(
                coordinates[selected, 0], coordinates[selected, 1],
                s=13, alpha=0.65, color=colors[category], linewidths=0,
                label=f"{category} (n={counts[category]})",
            )
    ax.legend(fontsize=8, loc="best", frameon=False)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")


PHARMACOPHORE_COLORS = {
    "Acceptor":    "#0072B2",  # blue
    "Donor":       "#D55E00",  # vermilion
    "Aromatic":    "#009E73",  # green
    "Hydrophobe":  "#E69F00",  # orange
    "Anion":       "#CC79A7",  # pink
    "Cation":      "#6A3D9A",  # purple
    "Halogen":     "#56B4E9",  # sky blue
    "ZnBinder":    "#8C564B",  # brown
}


def _shared_pharm_metadata(example, n_features):
    """Prefer the saved chemical vocabulary; never guess a type-ID mapping."""
    if example.get("pharm_type_names") is None:
        # Older caches may not store their vocabulary. Use the same ordered
        # project vocabulary the model uses, when it is available.
        try:
            from utils import P_TYPES
        except ImportError:
            P_TYPES = None
        if isinstance(P_TYPES, (tuple, list)) and all(
            isinstance(name, str) for name in P_TYPES
        ):
            example = {**example, "pharm_type_names": P_TYPES}

    rows = _pharmacophore_metadata(example, n_features)
    canonical = {name.casefold(): name for name in PHARMACOPHORE_COLORS}
    for row in rows:
        # Normalize spelling/case without changing the saved type ID.
        name = row["pharmacophore_type"].strip()
        row["pharmacophore_type"] = canonical.get(name.casefold(), name)
    return rows


def _shared_pharm_colors(names, plt):
    """Give every observed pharmacophore category its own color."""
    colors = {name: PHARMACOPHORE_COLORS[name]
              for name in names if name in PHARMACOPHORE_COLORS}
    unknown = sorted(set(names) - set(colors))
    # Extra types (including numeric IDs from very old caches) remain distinct.
    # Known chemical types retain their fixed colors across runs.
    palette = plt.get_cmap("hsv", max(1, len(unknown)))
    for i, name in enumerate(unknown):
        colors[name] = palette(i)
    return colors


class ResidueVisualizationSample:
    """Optional class-stratified sampling for plots, never for training."""

    def __init__(self, settings, seed):
        self.samples = {}
        self.stratified = settings.get("mode", "uniform") == "stratified"
        if self.stratified:
            budgets = {
                "interacting": settings.get("max_interacting"),
                "near non-interacting": settings.get("max_near", 2000),
                "distant non-interacting": settings.get("max_distant", 2000),
                "non-interacting": settings.get("max_unknown_distance", 200),
                "masked": settings.get("max_masked", 200),
            }
            for i, (name, count) in enumerate(budgets.items()):
                # None retains all samples of this class. Zero disables it.
                if count != 0:
                    self.samples[name] = EmbeddingSample(
                        int(count) if count is not None else np.iinfo(np.int64).max,
                        seed + i,
                    )
        else:
            self.samples["all"] = EmbeddingSample(settings["max_points"], seed)

    def add(self, vectors, rows):
        for name, sample in self.samples.items():
            ids = [i for i, row in enumerate(rows)
                   if name == "all" or row["plot_group"] == name]
            if ids:
                sample.add(vectors[ids], [rows[i] for i in ids])

    def combined(self):
        samples = [s for s in self.samples.values() if s.vectors is not None]
        if not samples:
            raise ValueError("No residues available for UMAP")
        return SimpleNamespace(
            vectors=np.concatenate([s.vectors for s in samples]),
            rows=[r for s in samples for r in s.rows],
            seen=sum(s.seen for s in self.samples.values()),
        )


def residue_plot_groups(example, rows):
    """Observed chemistry and geometry color annotations, applied after inference."""
    distances = example.get("site_distances")
    valid = example.get("site_dist_valid")
    if distances is not None and valid is not None:
        distances, valid = _numpy(distances), _numpy(valid)
    for i, row in enumerate(rows):
        label = row["site_label"]
        if label == "interacting":
            group = "interacting"
        elif label in ("non-interacting", "outside-pocket"):
            group = "non-interacting"
            if distances is not None and valid is not None and valid[i]:
                group = "near non-interacting" if distances[i] < 8 else "distant non-interacting"
        else:
            group = "masked"
        row.update(entity="residue", plot_group=group)
    return rows


def plot_shared_world_umap(model, dataset, output_dir, settings, *, seed, split, epoch):
    """Collect matched samples for pre-geometry, post-geometry and final UMAPs."""
    import torch

    model.eval()
    joint = _joint_settings(settings)
    max_points = settings.get("max_points", 5000)
    stages = joint.get("stages", ["final"])
    if not stages or any(stage not in ("pre", "geometry", "final") for stage in stages):
        raise ValueError("joint.stages must contain pre, geometry or final")
    stage_keys = {
        "pre": ("pre_geometry_residue_tokens", "pre_geometry_pharmacophore_tokens"),
        "geometry": ("geometry_residue_tokens", "geometry_pharmacophore_tokens"),
        "final": ("world_residue_tokens", "world_pharmacophore_tokens"),
    }
    sampling = dict(settings.get("residue_sampling", {}), max_points=max_points)
    samples = {
        stage: (ResidueVisualizationSample(sampling, seed), EmbeddingSample(max_points, seed + 1))
        for stage in stages
    }
    interaction_names = tuple(model.interaction_types)
    prototypes = None
    from models.trigonometry import forward_pair_example

    with torch.no_grad():
        for example in dataset:
            if joint.get("complex_id") not in (None, example["complex_id"]):
                continue
            out = forward_pair_example(model, example, return_embeddings=True)
            if prototypes is None:
                prototypes = _numpy(out["world_relation_tokens"].float())
            r_rows = _residue_metadata(example, _numpy(out["site_logits"].sigmoid()))
            r_rows = residue_plot_groups(example, r_rows)
            p_rows = _shared_pharm_metadata(example, len(out["world_pharmacophore_tokens"]))
            p_rows = [{**p, "entity": "pharmacophore"} for p in p_rows]
            for stage, (residue_sample, pharm_sample) in samples.items():
                r_key, p_key = stage_keys[stage]
                if r_key not in out or p_key not in out:
                    raise ValueError(f"Model does not expose {stage} embeddings")
                residue_sample.add(_numpy(out[r_key].float()), r_rows)
                pharm_sample.add(_numpy(out[p_key].float()), p_rows)

    if prototypes is None:
        raise ValueError("No complexes available for shared-world UMAP")
    for stage, (residue_sample, ligands) in samples.items():
        residues = residue_sample.combined()
        # Prototypes are only semantically meaningful in the final chemical space.
        stage_prototypes = prototypes if stage == "final" else None
        draw_shared_umap(residues, ligands, stage_prototypes, interaction_names,
                         output_dir, settings, seed=seed, split=split, epoch=epoch, stage=stage)


def draw_shared_umap(residues, ligands, prototypes, interaction_names,
                     output_dir, settings, *, seed, split, epoch, stage):
    """Fit a stage-specific projection; do not compare coordinates across fits."""
    rows = residues.rows + ligands.rows
    vectors = [residues.vectors, ligands.vectors]
    if prototypes is not None:
        vectors.append(prototypes)
        rows += [{"entity": "relation prototype", "interaction_type": name,
                  "relation_index": k} for k, name in enumerate(interaction_names)]
    combined = SimpleNamespace(vectors=np.concatenate(vectors), rows=rows)
    coordinates = _project(combined, settings, seed)
    if coordinates is None:
        return

    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(12.0, 8.0), constrained_layout=True)
    categories = np.asarray([row["entity"] for row in rows])
    pharm_names = np.asarray([row.get("pharmacophore_type", "") for row in rows])

    # Color using observed PLIP site supervision, not predicted proximity.
    # Unknown/masked residues remain distinct from reliable negative labels.
    residue_mask = categories == "residue"
    labels = np.asarray([row.get("plot_group", "") for row in rows])
    groups = [
        ("masked", ("masked", "unlabeled"), "#BFC5CC", 11, 0.35, 1),
        ("distant non-interacting", ("distant non-interacting",), "#397FB5", 13, 0.55, 1),
        ("near non-interacting", ("near non-interacting",), "#D97706", 18, 0.75, 2),
        ("non-interacting (unknown distance)", ("non-interacting",), "#64748b", 13, 0.55, 1),
        ("interacting", ("interacting",), "#D62728", 34, 0.95, 3),
    ]
    for name, categories_for_group, color, size, alpha, zorder in groups:
        mask = residue_mask & np.isin(labels, categories_for_group)
        if not mask.any():
            continue
        ax.scatter(*coordinates[mask].T, color=color, marker="o",
                   s=size, alpha=alpha, linewidths=0, zorder=zorder,
                   label=f"Residue: {name} (n={mask.sum():,})")

    # Each pharmacophore type has its own explicit legend entry.
    ligand_mask = categories == "pharmacophore"
    observed = set(pharm_names[ligand_mask])
    order = [name for name in PHARMACOPHORE_COLORS if name in observed]
    order += sorted(observed - set(order))
    colors = _shared_pharm_colors(order, plt)
    for name in order:
        mask = ligand_mask & (pharm_names == name)
        ax.scatter(*coordinates[mask].T, color=colors[name], marker="^",
                   s=22, alpha=0.78, linewidths=0, zorder=2,
                   label=f"{name} (n={mask.sum():,})")

    # Black stars are the global learned interaction prototypes. Their names
    # identify the relation types; the shapes distinguish them from features.
    relation_mask = categories == "relation prototype"
    if relation_mask.any():
        ax.scatter(*coordinates[relation_mask].T, color="#222222", marker="*",
                   s=200, edgecolors="white", linewidths=0.8, zorder=4,
                   label=f"Interaction prototypes (n={relation_mask.sum()})")
    offsets = ((8, 10), (8, -12), (-8, 12), (-8, -14),
               (12, 19), (12, -20), (-12, 24))
    for j, index in enumerate(np.flatnonzero(relation_mask)):
        dx, dy = offsets[j % len(offsets)]
        ax.annotate(
            rows[index]["interaction_type"], coordinates[index],
            xytext=(dx, dy), textcoords="offset points",
            ha="left" if dx >= 0 else "right", va="center",
            fontsize=9, fontweight="medium", zorder=5,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.87),
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.7),
        )

    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5),
              title="Observed residue status / entity type", fontsize=9,
              frameon=False, scatterpoints=1, markerscale=1.15)
    ax.set(xlabel="UMAP 1", ylabel="UMAP 2",
           title=f"{stage.capitalize()} latent space — {split}, epoch {epoch}")
    ax.margins(0.12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    output_dir.mkdir(parents=True, exist_ok=True)
    # Preserve the previous filenames for training and plotting scripts.
    stem = {"final": "shared_world_umap", "pre": "pre_geometry_umap",
            "geometry": "post_geometry_umap"}[stage]
    fig.savefig(output_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    _save_projection(combined, coordinates, output_dir / f"{stem}.csv")
    print(
        f"{stage} UMAP | residues {len(residues.rows):,}/{residues.seen:,} | "
        f"pharmacophores {len(ligands.rows):,}/{ligands.seen:,} "
        f"({len(observed)} types) | interaction prototypes {int(relation_mask.sum())}"
    )


def plot_embedding_umaps(model, dataset, output_dir, settings, *, seed, split, epoch):
    """Plot the three shared stages plus individual residue and ligand UMAPs."""
    import torch
    from models.trigonometry import forward_pair_example

    if _joint_settings(settings).get("enabled", True):
        plot_shared_world_umap(model, dataset, output_dir, settings,
                               seed=seed, split=split, epoch=epoch)

    plt = _pyplot()
    model.eval()
    use_site_hidden = settings.get("residue_representation", "site_hidden") != "protein_tokens"
    max_points = settings.get("max_points", 5000)
    ligand_sample = EmbeddingSample(max_points, seed)
    residue_sample = EmbeddingSample(max_points, seed + 1)
    with torch.no_grad():
        for example in dataset:
            output = forward_pair_example(model, example, return_embeddings=True)
            ligand_vectors = _numpy(output["ligand_tokens"].float())
            residue_key = "site_embeddings" if use_site_hidden else "protein_tokens"
            residue_vectors = _numpy(output[residue_key].float())
            scores = _numpy(output["site_logits"].sigmoid())
            ligand_sample.add(ligand_vectors, _shared_pharm_metadata(example, len(ligand_vectors)))
            residue_sample.add(residue_vectors, _residue_metadata(example, scores))

    output_dir.mkdir(parents=True, exist_ok=True)
    caption = f"{split} split · checkpoint epoch {epoch}"

    coordinates = _project(ligand_sample, settings, seed)
    if coordinates is not None:
        labels = [row["pharmacophore_type"] for row in ligand_sample.rows]
        order = sorted(set(labels))
        colors = _shared_pharm_colors(order, plt)
        fig, ax = plt.subplots(figsize=(8.5, 6.3), constrained_layout=True)
        _categorical_scatter(ax, coordinates, labels, colors, order)
        ax.set_title(f"Adapted ligand pharmacophore embeddings\n{caption}")
        fig.savefig(output_dir / "ligand_pharmacophores_umap.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        _save_projection(ligand_sample, coordinates, output_dir / "ligand_pharmacophores_umap.csv")

    coordinates = _project(residue_sample, settings, seed)
    if coordinates is not None:
        labels = [row["observed_proximity"] for row in residue_sample.rows]
        colors = {
            "masked": "#BFC5CC",
            "unlabeled": "#BFC5CC",
            "outside-pocket": "#397FB5",
            "non-interacting": "#397FB5",
            "interacting": "#D62728",
        }
        fig, (ax_labels, ax_scores) = plt.subplots(
            1, 2, figsize=(13, 5.8), constrained_layout=True,
        )
        colors = {"masked": "#BFC5CC", "beyond 8 Å": "#397FB5", "within 8 Å": "#D62728"}
        _categorical_scatter(ax_labels, coordinates, labels, colors, list(colors))
        ax_labels.set_title("Observed ligand proximity within 8 Å")
        artist = ax_scores.scatter(
            coordinates[:, 0], coordinates[:, 1],
            c=[row["site_score"] for row in residue_sample.rows],
            cmap="viridis", vmin=0, vmax=1, s=13, alpha=0.75, linewidths=0,
        )
        ax_scores.set_xlabel("UMAP 1")
        ax_scores.set_ylabel("UMAP 2")
        ax_scores.set_title("Predicted proximity within 8 Å")
        fig.colorbar(artist, ax=ax_scores, label="Sigmoid score")
        title = "Ligand-conditioned residue site embeddings" if use_site_hidden else "Adapted residue tokens"
        fig.suptitle(f"{title}\n{caption}")
        fig.savefig(output_dir / "residue_sites_umap.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        _save_projection(residue_sample, coordinates, output_dir / "residue_sites_umap.csv")

    print(
        f"UMAP samples | ligand {len(ligand_sample.rows)}/{ligand_sample.seen} | "
        f"residues {len(residue_sample.rows)}/{residue_sample.seen}"
    )


def plot_geometric_curves(history, output_dir, best_epoch):
    plt = _pyplot()
    fields = [
        ("site", "Site distogram CE"), ("pharm_distogram", "Pair distogram CE"),
        ("pair", "Typed chemical BCE"), ("pharm_rank", "Retrieval loss"),
        ("site_near_distance_mae", "Site near-distance MAE (Å)"),
        ("pharm_near_distance_mae", "Pair near-distance MAE (Å)"),
        ("near_pharm_auprc", "Near-pair AP (8 Å)"),
        ("pair_macro_auprc", "Typed macro AP"),
        ("pharm_retrieval_full_mrr", "Full-protein MRR"),
        ("pharm_retrieval_full_recall5", "Full-protein Recall@5"),
        ("site_auprc", "Site AP"), ("near_typed_auprc", "Near-typed AP (8 Å)"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, fields):
        for split in ("train", "val", "pilot"):
            rows = [r for r in history if r["split"] == split and r.get(key) is not None]
            if rows:
                ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], label=split)
        warmup = [r["epoch"] for r in history if r.get("geometry_warmup")]
        if warmup:
            ax.axvspan(0.5, max(warmup)+0.5, color="#8494aa", alpha=.12)
        ax.axvline(best_epoch, color="gray", linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.savefig(output_dir / "geometric_metrics.png", dpi=180)
    plt.close(fig)


def plot_retrieval_curves(history, output_dir, best_epoch):
    """Compare the chemical decoder against available retrieval baselines."""
    plt = _pyplot()
    methods = [
        ("pharm_retrieval", "Final head"),
        ("pharm_retrieval_unmasked", "Unmasked typed max"),
        ("pharm_retrieval_cosine_final", "Final node cosine"),
        ("pharm_retrieval_latent_geometry", "Latent geometry"),
        ("pharm_retrieval_site", "Site only"),
        ("pharm_retrieval_geometry", "Geometry only"),
        ("pharm_retrieval_shared", "Shared cosine"),
        ("pharm_retrieval_gated", "Site × pharmacophore"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), constrained_layout=True)
    for ax, (metric, title) in zip(axes, (
        ("mrr", "MRR"), ("recall5", "Recall@5"),
        ("hits1", "Hits@1"), ("macro_ap", "Query macro AP"),
    )):
        for prefix, label in methods:
            key = f"{prefix}_full_{metric}"
            rows = [r for r in history if r["split"] in ("val", "pilot") and r.get(key) is not None]
            if rows:
                ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], label=label)
        warmup = [r["epoch"] for r in history if r.get("geometry_warmup")]
        if warmup:
            ax.axvspan(0.5, max(warmup)+0.5, color="#8494aa", alpha=.12)
        ax.axvline(best_epoch, color="gray", linestyle="--")
        ax.set(title=title, xlabel="Epoch", ylim=(0, 1))
        ax.grid(alpha=.2)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=8)
    fig.suptitle("Full-protein retrieval (validation)")
    fig.savefig(output_dir / "hierarchical_metrics.png", dpi=180)
    plt.close(fig)


def plot_typed_curves(history, output_dir, best_epoch):
    """Typed decoder AP and ROC-AUC, full protein versus near-contact."""
    types = ["HBOND", "HYDROPHOBIC", "SALT_BRIDGE", "PI_STACK",
             "PI_CATION", "HALOGEN_BOND", "WATER_BRIDGE"]
    types = [t for t in types if any(f"pair_{t}_auprc" in r for r in history)]
    if not types:
        return
    plt = _pyplot()
    fig, axes = plt.subplots(2, len(types), figsize=(3.4 * len(types), 6.5),
                             squeeze=False, constrained_layout=True)
    for i, metric in enumerate(("auprc", "auroc")):
        for ax, name in zip(axes[i], types):
            for prefix, split, color, style, label in (
                ("pair", "train", "#2574A9", "--", "Train full"),
                ("pair", "val", "#E07A30", "-", "Validation full"),
                ("near", "val", "#16835C", "-", "Validation <8 Å"),
            ):
                key = f"{prefix}_{name}_{metric}"
                rows = [r for r in history if (r["split"] == split or
                        (split == "val" and r["split"] == "pilot")) and r.get(key) is not None]
                if rows:
                    ax.plot([r["epoch"] for r in rows], [r[key] for r in rows],
                            color=color, linestyle=style, label=label)
            ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1)
            ax.set(title=f"{name} — {metric.upper()}", xlabel="Epoch", ylim=(0, 1))
            ax.grid(alpha=.2)
    if axes[0, 0].get_legend_handles_labels()[0]:
        axes[0, 0].legend(fontsize=8)
    fig.savefig(output_dir / "typed_interaction_metrics.png", dpi=180)
    plt.close(fig)


def plot_orientation_curves(history, output_dir, best_epoch):
    if not any(r.get("pharm_approach_angle_mae") is not None for r in history):
        return
    plt = _pyplot()
    fields = [
        ("pharm_approach", "Approach loss"),
        ("pharm_bound_direction", "Bound direction loss"),
        ("pharm_approach_angle_mae", "Approach angular MAE (°)"),
        ("pharm_bound_direction_angle_mae", "Bound direction angular MAE (°)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, fields):
        for split in ("train", "val", "pilot"):
            rows = [r for r in history if r["split"] == split and r.get(key) is not None]
            if rows:
                ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], label=split)
        for stage in (2, 3):
            epochs = [r["epoch"] for r in history if r.get("stage_id") == stage]
            if epochs:
                ax.axvline(min(epochs) - .5, color="gray", linestyle=":")
        ax.axvline(best_epoch, color="gray", linestyle="--")
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=.2)
    axes[0, 0].legend()
    fig.savefig(output_dir / "orientation_metrics.png", dpi=180)
    plt.close(fig)


def plot_history_curves(history, output_dir, best_epoch, *, threshold=0.5):
    """One plotting entry point for training and offline history recovery."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(history, output_dir, best_epoch, threshold=threshold)
    if any("pharm_distogram" in row for row in history):
        plot_geometric_curves(history, output_dir, best_epoch)
    if any(r.get("pharm_retrieval_full_mrr") is not None for r in history):
        plot_retrieval_curves(history, output_dir, best_epoch)
    plot_typed_curves(history, output_dir, best_epoch)
    plot_orientation_curves(history, output_dir, best_epoch)


def main():
    """Regenerate curves from history.csv without loading a model."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--best-epoch", type=int)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    with args.history.open(newline="", encoding="utf-8-sig") as handle:
        history = []
        for row in csv.DictReader(handle):
            values = {"split": row["split"], "epoch": int(row["epoch"])}
            values.update({k: float(v) if v not in ("", None) else None
                           for k, v in row.items() if k not in ("split", "epoch")})
            history.append(values)
    best_epoch = args.best_epoch
    threshold = args.threshold
    metrics_path = args.history.parent / "metrics.json"
    if metrics_path.exists():
        summary = json.loads(metrics_path.read_text())
        if best_epoch is None:
            best_epoch = summary.get("best_epoch")
        if threshold is None:
            threshold = summary.get("metrics_threshold", .5)
    if best_epoch is None:
        val = [r for r in history if r["split"] in ("val", "pilot")
               and r.get("pharm_retrieval_full_mrr") is not None]
        if not val:
            parser.error("Supply --best-epoch when validation MRR is unavailable")
        best_epoch = max(val, key=lambda r: r["pharm_retrieval_full_mrr"])["epoch"]
    output_dir = args.output_dir or args.history.parent
    plot_history_curves(history, output_dir, best_epoch,
                        threshold=.5 if threshold is None else threshold)
    print(f"Recreated training figures for checkpoint epoch {best_epoch}: {output_dir}")


if __name__ == "__main__":
    main()
