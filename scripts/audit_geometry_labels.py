"""Audit V4 geometry labels before choosing distogram bins and loss weights.

Use the configured train split, or explicitly use --all-dummy for a pilot.
No label files, embeddings or checkpoints are modified.

python -m scripts.audit_geometry_labels     --config configs/config.yaml   --all-dummy

"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

EDGES = np.array([0, 2, 3, 4, 5, 6, 8, 12, 20, np.inf])
CUTOFFS = [4, 6, 8, 12, 20, np.inf]


def oracle_rows(distance, target):
    """Exact pooled average precision and AUROC, with tied scores grouped."""
    if not len(distance):
        return []
    order = np.argsort(distance)
    d, y = distance[order], target[order].astype(np.int64)
    ends = np.r_[np.flatnonzero(d[1:] != d[:-1]), len(d) - 1]
    n = ends + 1
    pos = np.cumsum(y)[ends]
    neg = n - pos
    dp = np.diff(pos, prepend=0)
    dn = np.diff(neg, prepend=0)
    ap_num = np.cumsum(dp * pos / n)
    auc_num = np.cumsum(dn * (pos - 0.5 * dp))
    rows = []
    for cutoff in CUTOFFS:
        j = np.searchsorted(d[ends], cutoff, side="left") - 1
        p, q = (int(pos[j]), int(neg[j])) if j >= 0 else (0, 0)
        rows.append(dict(
            cutoff_A=cutoff if np.isfinite(cutoff) else "all",
            positives=p, negatives=q,
            prevalence=p / (p + q) if p + q else None,
            positive_coverage=p / pos[-1] if pos[-1] else None,
            distance_auprc=float(ap_num[j] / p) if p else None,
            distance_auroc=float(auc_num[j] / (p * q)) if p and q else None,
        ))
    return rows


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    import torch
    from utils.utils import load_config, project_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--label-dir")
    parser.add_argument("--split-file")
    parser.add_argument("--all-dummy", action="store_true",
                        help="Explore all completed dummy caches, not a held-out evaluation.")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--output-dir", default="results/geometry_audit")
    args = parser.parse_args()

    cfg = load_config(project_path(args.config))
    settings = cfg.get("pair", {})
    root = project_path(cfg["data"])
    label_dir = project_path(args.label_dir or settings.get("geometry_label_dir")
                             or root / "pair_labels_v4_geometry")
    output = project_path(args.output_dir)
    files = {p.stem: p for p in label_dir.glob("*.pt")}
    manifest = label_dir / "manifest.csv"
    if manifest.exists():
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            completed = {r["complex_id"] for r in csv.DictReader(f)
                         if r["status"] == "completed"}
        files = {k: v for k, v in files.items() if k in completed}

    if args.all_dummy:
        if args.split_file:
            parser.error("--all-dummy and --split-file are mutually exclusive")
        ids = sorted(files)
        scope = "all_dummy_exploratory"
    else:
        split_path = args.split_file or settings.get("split_file")
        if not split_path:
            parser.error("Supply --split-file or explicitly use --all-dummy.")
        split = json.loads(project_path(split_path).read_text())
        all_ids = [cid for name in ("train", "val", "test") for cid in split[name]]
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("Duplicate or overlapping split IDs")
        ids = split["train"]
        scope = "train_only"

    missing = sorted(set(ids) - files.keys())
    if missing and not args.allow_missing:
        raise ValueError(f"Missing {len(missing)} caches: {missing[:10]}")
    selected = [cid for cid in ids if cid in files]
    if not selected:
        raise ValueError(f"No matching V4 caches in {label_dir}")

    geometry_hist = defaultdict(lambda: np.zeros(len(EDGES)-1, dtype=np.int64))
    coverage = defaultdict(lambda: np.zeros(5, dtype=np.int64))
    pooled = defaultdict(list)
    vocabulary = None

    def add(task, d, geom, y, valid):
        # Geometry distributions use all measured distances, not the PLIP mask.
        geometry_hist[task] += np.histogram(d[geom], EDGES)[0]
        joint = geom & valid
        coverage[task] += [d.size, geom.sum(), valid.sum(), joint.sum(),
                           ((y == 1) & valid & ~geom).sum()]
        # Oracle only uses entries that have both known chemistry and geometry.
        pooled[task].append((d[joint].astype(np.float32), y[joint].astype(np.uint8)))

    for i, cid in enumerate(selected, 1):
        cache = torch.load(files[cid], map_location="cpu", weights_only=False)
        if cache.get("format_version") != 4 or cache.get("complex_id") != cid:
            raise ValueError(f"{cid}: expected matching V4 cache")
        names = tuple(cache["interaction_types"])
        if vocabulary is None:
            vocabulary = names
        if names != vocabulary:
            raise ValueError(f"{cid}: interaction vocabulary mismatch")

        def arr(key):
            return cache[key].detach().cpu().numpy()

        sd, sm = arr("site_distances"), arr("site_dist_valid").astype(bool)
        pd, pm = arr("pharm_distances"), arr("pharm_dist_valid").astype(bool)
        add("site", sd, sm, arr("site_targets"), arr("site_valid").astype(bool))
        add("pharmacophore", pd, pm, arr("pharm_targets"), arr("pharm_valid").astype(bool))
        y, valid = arr("targets"), arr("valid").astype(bool)
        for k, name in enumerate(names):
            add(name, pd, pm, y[..., k], valid[..., k])
        if i % 100 == 0 or i == len(selected):
            print(f"Audited {i}/{len(selected)} complexes", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    bins, cutoff_rows, coverage_rows = [], [], []
    for name, parts in pooled.items():
        d = np.concatenate([part[0] for part in parts])
        y = np.concatenate([part[1] for part in parts])
        positive = np.histogram(d[y == 1], EDGES)[0]
        negative = np.histogram(d[y == 0], EDGES)[0]
        for j, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
            p, n = int(positive[j]), int(negative[j])
            bins.append(dict(task=name, lower_A=lo, upper_A=hi,
                             geometry_count=int(geometry_hist[name][j]),
                             positives=p, negatives=n,
                             prevalence=p/(p+n) if p+n else None))
        for row in oracle_rows(d, y):
            cutoff_rows.append(dict(task=name, **row))
        total, geometry, chemical, joint, lost = map(int, coverage[name])
        coverage_rows.append(dict(task=name, total=total, geometry_valid=geometry,
                                  chemistry_valid=chemical, jointly_valid=joint,
                                  positives_missing_geometry=lost,
                                  geometry_fraction=geometry/total if total else None))
        pooled[name] = []

    write_csv(output / "geometry_bins.csv", bins)
    write_csv(output / "distance_oracle.csv", cutoff_rows)
    write_csv(output / "coverage.csv", coverage_rows)
    (output / "summary.json").write_text(json.dumps(dict(
        scope=scope, requested=len(ids), audited=len(selected), missing=missing,
        complex_ids=selected, label_dir=str(label_dir)), indent=2))
    print(f"Scope: {scope} | complexes: {len(selected)} | missing: {len(missing)}")
    for row in cutoff_rows:
        if row["task"] == "pharmacophore":
            print(row)
    print(f"Reports saved in {output}")


if __name__ == "__main__":
    main()
