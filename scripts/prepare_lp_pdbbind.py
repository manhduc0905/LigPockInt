"""Copy whole PDBBind complex folders according to the official LP-PDBBind splits.

Notebook:
    from scripts.prepare_lp_pdbbind import prepare_lp_pdbbind
    result = prepare_lp_pdbbind(
        lp_csv="../data/LP-PDBBind/dataset/LP_PDBBind.csv",
        manifest=df_manifest,
        source_root="../data/PDBBind2020",
        dry_run=True,
    )

CLI (from the project root):
    python -u -m scripts.prepare_lp_pdbbind     \
        --manifest data/PDBBind2020/manifests/pdbbind2020/manifest.csv    \
        --include-unassigned     \
        --allow-missing     \
        --skip-existing     \
        --report-dir results/lp_pdbbind_match
"""
import argparse
import filecmp
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import pandas as pd


PDB_ID = re.compile(r"[0-9][a-z0-9]{3}")


def normalize_ids(values, label):
    """PDB IDs are case insensitive; reject unexpected identifier formats."""
    ids = values.astype("string").str.strip().str.lower()
    invalid = ~ids.str.fullmatch(PDB_ID.pattern, na=False)
    if invalid.any():
        raise ValueError(f"{label}: invalid PDB IDs: {values[invalid].head(10).tolist()}")
    return ids


def resolve_lp_ids(frame, split, column=None):
    """Find the PDB ID, not the protein functional description.

    LP-PDBBind CSV exports often save their original PDB ID index in
    "Unnamed: 0". Support that column, explicitly named ID columns, or
    the DataFrame index. A candidate is accepted only when its values
    are valid IDs, not merely because its column name looks plausible.
    """
    label = f"LP {split}"
    index_values = pd.Series(frame.index, index=frame.index)
    if column is not None:
        if column == "__index__":
            values = index_values
        elif column in frame.columns:
            values = frame[column]
        else:
            raise KeyError(f"{label}: ID column {column!r} not found; available: {list(frame.columns)}")
        return normalize_ids(values, f"{label}/{column}"), column

    candidates = {}
    # "header" is normally a PDB functional description, not an ID.
    # Retain it only as a backward-compatible option if all values are IDs.
    for name in ("complex_id", "pdb_id", "pdbid", "pdb", "Unnamed: 0", "header", "__index__"):
        if name == "__index__":
            values = index_values
        elif name in frame.columns:
            values = frame[name]
        else:
            continue
        cleaned = values.astype("string").str.strip().str.lower()
        # Avoid accidentally treating a numeric CSV row index as PDB IDs.
        if (len(cleaned) and cleaned.str.fullmatch(PDB_ID.pattern, na=False).all()
                and cleaned.str.contains(r"[a-z]", na=False).any()):
            candidates[name] = cleaned

    if not candidates:
        raise ValueError(
            f"{label}: no PDB ID column detected. Columns: {list(frame.columns)}; "
            f"index sample: {frame.index[:5].tolist()}. "
            "Specify lp_id_column='Unnamed: 0' (if it contains the IDs), "
            "another column name, or '__index__' for an index of PDB IDs."
        )

    name, ids = next(iter(candidates.items()))
    # Do not silently choose between different plausible identifier columns.
    if any(not ids.equals(other) for other in candidates.values()):
        raise ValueError(
            f"{label}: different plausible ID columns {list(candidates)}. "
            "Specify lp_id_column explicitly."
        )
    return ids, name


def is_inside(path, parent):
    """Return True if path is at or below parent (both absolute)."""
    return path == parent or parent in path.parents


def absolute_path(value):
    # Relative manifest paths are interpreted relative to the project cwd.
    return Path(os.path.abspath(Path(value).expanduser()))


def same_tree(source, destination, *, quick=False):
    """Check that every ORIGINAL source entry is already present.

    Additional destination files (e.g. PLIP reports or generated profiles)
    are allowed and are never removed. Standard mode compares file bytes.
    Quick mode uses file size plus copied modification time to avoid
    reading identical files; a timestamp mismatch falls back to byte
    comparison. This is a metadata shortcut, not a full checksum check.
    """
    def visit(src, dst, ancestors):
        resolved = src.resolve()
        if resolved in ancestors:
            raise ValueError(f"Source contains a directory symlink cycle: {src}")
        if dst.is_symlink() or not dst.is_dir():
            return False
        ancestors = ancestors | {resolved}
        for a in src.iterdir():
            b = dst / a.name
            # copytree materializes source symlinks by default. Do not
            # accept destination symlinks in place of required originals.
            if b.is_symlink():
                return False
            if a.is_dir():
                if not visit(a, b, ancestors):
                    return False
            elif a.is_file() and b.is_file():
                source_stat, dest_stat = a.stat(), b.stat()
                if source_stat.st_size != dest_stat.st_size:
                    return False
                if quick and source_stat.st_mtime_ns == dest_stat.st_mtime_ns:
                    continue
                if not filecmp.cmp(a, b, shallow=False):
                    return False
            else:
                return False
        return True

    return visit(source, destination, set())


def prepare_lp_partitions(
    df_train, df_val, df_test, df_manifest, *,
    df_unassigned=None,
    source_root="data/PDBBind2020",
    output_root=None,
    dry_run=True,
    allow_missing=False,
    lp_id_column=None,
    skip_existing=False,
):
    """Match LP PDB IDs to manifest IDs, copy folders, and write split manifests.

    lp_id_column can name a CSV column or "__index__"; None auto-detects.

    This preserves the provided LP partition exactly; no random splitting.
    Repeated rows within one LP split refer to one copied complex.
    Missing IDs or missing source folders/proteins block actual copying unless
    allow_missing=True. Never overwrites a different existing complex directory.
    skip_existing=True uses a quicker metadata check instead of reading
    every existing file; both modes reuse complete existing copies.
    """
    source_root = absolute_path(source_root).resolve()
    output_root = absolute_path(output_root or source_root.parent).resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(f"Missing PDBBind source root: {source_root}")

    # 1. Normalize the keys and verify that train/val/test do not overlap.
    lp = {}
    for split, frame in (("train", df_train), ("val", df_val), ("test", df_test)):
        normalized, id_source = resolve_lp_ids(frame, split, lp_id_column)
        print(f"LP {split}: using PDB IDs from {id_source!r}")
        lp[split] = frame.copy()
        lp[split]["complex_id"] = normalized
    ids = {split: set(frame["complex_id"]) for split, frame in lp.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = ids[a] & ids[b]
        if overlap:
            raise ValueError(f"LP split overlap {a}/{b}: {sorted(overlap)[:20]}")

    # Optionally keep complexes without an official split in a fourth
    # directory. Never assign these records to train/val/test. If an ID
    # already appears in an official split, do not duplicate its folder.
    if df_unassigned is not None and len(df_unassigned):
        normalized, id_source = resolve_lp_ids(df_unassigned, "unassigned", lp_id_column)
        print(f"LP unassigned: using PDB IDs from {id_source!r}", flush=True)
        unassigned = df_unassigned.copy()
        unassigned["complex_id"] = normalized
        already_assigned = normalized.isin(set.union(*ids.values()))
        if already_assigned.any():
            print(f"Unassigned rows already in an official split: {int(already_assigned.sum()):,}; "
                  "these complexes will be copied only in their official split.", flush=True)
        unassigned = unassigned.loc[~already_assigned].copy()
        if len(unassigned):
            lp["unassigned"] = unassigned
            ids["unassigned"] = set(unassigned["complex_id"])

    # 2. Keep all original manifest fields. A complex must identify one
    # unambiguous source entry, not an arbitrary record among duplicates.
    manifest = df_manifest.copy()
    if "complex_id" not in manifest.columns and manifest.index.name == "complex_id":
        manifest = manifest.reset_index()
    if not {"complex_id", "protein_path"}.issubset(manifest.columns):
        raise KeyError("Manifest must have complex_id and protein_path columns")
    manifest["complex_id"] = normalize_ids(manifest["complex_id"], "PDBBind manifest")
    manifest = manifest[manifest["complex_id"].isin(set.union(*ids.values()))]
    manifest = manifest.drop_duplicates()
    duplicated = manifest["complex_id"].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            "Ambiguous manifest records for: "
            f"{sorted(manifest.loc[duplicated, 'complex_id'].unique())[:20]}. "
            "Resolve duplicates explicitly before copying."
        )
    manifest = manifest.set_index("complex_id", drop=False)

    # Report cheap ID-only coverage before checking thousands of files.
    # "Absent in manifest" is different from "missing new_split" and
    # different again from a manifest record whose source file is absent.
    manifest_ids = set(manifest.index)
    manifest_summary = pd.DataFrame.from_dict({
        name: {
            "requested_unique": len(assigned),
            "in_manifest": len(assigned & manifest_ids),
            "not_in_manifest": len(assigned - manifest_ids),
        } for name, assigned in ids.items()
    }, orient="index")
    print("\nManifest ID coverage (before filesystem checks):", flush=True)
    print(manifest_summary.to_string(), flush=True)

    # 3. Plan every copy and rebase the path columns to the target folder.
    # protein_path.parent identifies the complete complex directory regardless
    # of the year/category in which the complex is stored.
    plans, matched, missing, summary = {}, {}, {}, {}
    path_fields = [c for c in manifest.columns if c.endswith("_path")]
    extra_fields = ["lp_split", "source_complex_dir", "complex_dir"]
    columns = list(manifest.columns) + [c for c in extra_fields if c not in manifest.columns]
    for split, frame in lp.items():
        dest_root = output_root / f"LP_PDBBind_{split}"
        if is_inside(dest_root.resolve(), source_root):
            raise ValueError("Destination cannot be inside the source dataset")
        if dest_root.is_symlink():
            raise ValueError(f"Destination root is a symlink: {dest_root}")
        plans[split], rows, absent = [], [], []
        unique_ids = frame["complex_id"].drop_duplicates()
        total = len(unique_ids)
        print(f"Checking {split}: {total:,} unique complex IDs", flush=True)
        for number, cid in enumerate(unique_ids, 1):
            if number > 1 and (number - 1) % 500 == 0:
                print(f"  {split}: checked {number - 1:,}/{total:,}", flush=True)
            if cid not in manifest.index:
                absent.append({"complex_id": cid, "reason": "not_in_manifest"})
                continue
            row = manifest.loc[cid].to_dict()
            if pd.isna(row["protein_path"]) or not str(row["protein_path"]).strip():
                absent.append({"complex_id": cid, "reason": "missing_protein_path"})
                continue
            protein = absolute_path(row["protein_path"])
            source = protein.parent
            if source.name.lower() != cid or not is_inside(source.resolve(), source_root):
                raise ValueError(f"{cid}: invalid source complex directory {source}")
            if not source.is_dir() or not protein.is_file():
                absent.append({"complex_id": cid, "reason": "missing_source_folder_or_protein"})
                continue
            destination = dest_root / cid
            if is_inside(destination.resolve(), source_root):
                raise ValueError(f"{cid}: destination resolves inside source dataset")

            # Preserve missing path values and status fields; rewrite only
            # paths inside this complex so the output manifest is usable.
            for key in path_fields:
                value = row[key]
                if pd.isna(value) or not str(value).strip():
                    continue
                path = absolute_path(value)
                if not is_inside(path, source):
                    raise ValueError(f"{cid}: manifest field {key} points outside {source}: {path}")
                row[key] = str(destination / path.relative_to(source))
            row.update(lp_split=split, source_complex_dir=str(source), complex_dir=str(destination))
            rows.append(row)
            plans[split].append((source, destination))

        print(f"  {split}: checked {total:,}/{total:,}; "
              f"matched {len(rows):,}; missing {len(absent):,}", flush=True)
        matched[split] = pd.DataFrame(rows, columns=columns)
        missing[split] = pd.DataFrame(absent, columns=["complex_id", "reason"])
        summary[split] = {
            "lp_rows": len(frame), "requested_unique": len(ids[split]),
            "matched": len(rows), "missing": len(absent),
        }

        # Stale complex folders would be picked up by later glob-based
        # embedding scripts, so refuse to mix them into the official split.
        if dest_root.exists():
            wanted = set(matched[split]["complex_id"])
            stale = [p.name for p in dest_root.iterdir()
                     if p.is_dir() and PDB_ID.fullmatch(p.name.lower())
                     and p.name not in wanted]
            if stale:
                raise ValueError(f"{dest_root} has unexpected complex directories: {stale[:20]}")

    # 4. Check every existing destination, even in dry-run mode.
    # Complete originals in the correct split are reused. Extra processed
    # files remain untouched. Incomplete or conflicting folders are reported
    # rather than silently discarded, overwritten, or counted as complete.
    reuse = set()
    mode = "size/timestamp with bytewise fallback" if skip_existing else "bytewise"
    print(f"\nChecking existing destination folders ({mode})", flush=True)
    for split, split_plans in plans.items():
        existing = [(src, dst) for src, dst in split_plans
                    if dst.exists() or dst.is_symlink()]
        print(f"  {split}: {len(existing):,} existing; "
              f"{len(split_plans) - len(existing):,} new", flush=True)
        for number, (source, destination) in enumerate(existing, 1):
            if destination.is_symlink():
                raise ValueError(f"Destination is a symlink: {destination}")
            if not same_tree(source, destination, quick=skip_existing):
                raise FileExistsError(
                    f"Existing destination is incomplete or differs from source: {destination}. "
                    "No existing files were overwritten."
                )
            reuse.add(destination)
            if number % 500 == 0 or number == len(existing):
                print(f"  {split}: verified {number:,}/{len(existing):,} existing folders",
                      flush=True)
        summary[split]["skip_existing"] = len(existing)
        summary[split]["to_copy"] = len(split_plans) - len(existing)

    print("\nFinal coverage (after filesystem checks):", flush=True)
    print(pd.DataFrame(summary).T.to_string(), flush=True)
    for split, table in missing.items():
        if len(table):
            print(f"Missing {split} by reason: {table['reason'].value_counts().to_dict()}", flush=True)
            print(f"First 20 missing {split} IDs:\n{table.head(20).to_string(index=False)}", flush=True)

    result = {"summary": pd.DataFrame(summary).T, "manifest_summary": manifest_summary,
              "matched": matched, "missing": missing}
    if dry_run:
        print("Dry run: no files copied or changed.", flush=True)
        return result
    if any(len(table) for table in missing.values()) and not allow_missing:
        raise ValueError("Some official LP IDs are unavailable. Inspect missing IDs or explicitly set allow_missing=True.")

    result["summary"]["copied"] = 0
    result["summary"]["skipped"] = 0

    # 5. Copy entire folders, not just selected PDB/SDF/MOL2 files.
    # Stage each copy in a temporary sibling so a failed copy cannot leave a
    # partially populated final complex directory.
    for split, split_plans in plans.items():
        dest_root = output_root / f"LP_PDBBind_{split}"
        dest_root.mkdir(parents=True, exist_ok=True)
        copied = skipped = 0
        for i, (source, destination) in enumerate(split_plans, 1):
            if destination in reuse:
                skipped += 1
            else:
                with TemporaryDirectory(prefix=".copy_", dir=dest_root) as temp:
                    staged = Path(temp) / destination.name
                    shutil.copytree(source, staged)
                    if destination.exists():
                        raise FileExistsError(destination)
                    staged.rename(destination)
                copied += 1
            if i % 100 == 0 or i == len(split_plans):
                print(f"{split}: {i:,}/{len(split_plans):,} | "
                      f"copied {copied:,} | skipped {skipped:,}", flush=True)
        result["summary"].loc[split, "copied"] = copied
        result["summary"].loc[split, "skipped"] = skipped

        # Manifest keeps original PDBBind information and new absolute paths.
        matched[split].to_csv(dest_root / "manifest.csv", index=False)
        missing[split].to_csv(dest_root / "missing_complexes.csv", index=False)
        # Preserve all LP metadata (including affinity and clustering fields)
        # separately, without introducing duplicate rows in the manifest.
        lp[split][lp[split]["complex_id"].isin(matched[split]["complex_id"])].to_csv(
            dest_root / "lp_metadata.csv", index=False
        )

    # Exact available LP partitions for the future PairDataset loader.
    split_file = output_root / "LP_PDBBind.split.json"
    split_file.write_text(json.dumps({
        name: matched[name]["complex_id"].tolist()
        for name in ("train", "val", "test")
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved split IDs: {split_file}")
    return result



def prepare_lp_pdbbind(
    lp_csv, manifest, *,
    source_root="data/PDBBind2020",
    output_root=None,
    dry_run=True,
    allow_missing=False,
    lp_id_column=None,
    include_unassigned=False,
    skip_existing=False,
):
    """Read the LP-PDBBind CSV and reproduce its existing new_split partition.

    Parameters
    ----------
    lp_csv : str or Path
        Original LP_PDBBind.csv, containing IDs and the new_split column.
    manifest : str, Path or pandas.DataFrame
        PDBBind2020 manifest CSV path or a previously loaded dataframe.
    dry_run : bool
        True previews the match; False copies complete complex directories.
    skip_existing : bool
        True uses fast size/timestamp verification for previously copied
        files. False verifies their contents byte-for-byte. Both skip
        existing complete folders.

    The official split assignment comes exclusively from new_split.
    Set include_unassigned=True to copy other records into a separate
    LP_PDBBind_unassigned directory. They never enter the official split JSON.
    """
    # Read the full LP dataset once. No need to create separate split CSVs.
    df = pd.read_csv(lp_csv)
    if "new_split" not in df.columns:
        raise KeyError("LP_PDBBind.csv must contain a 'new_split' column")

    # Preserve the official partitions. Normalize whitespace and letter case
    # only; never perform a random split or rebalance records here.
    membership = df["new_split"].astype("string").str.strip().str.lower()
    splits = {}
    for name in ("train", "val", "test"):
        splits[name] = df.loc[membership.eq(name).fillna(False)].copy()
        if splits[name].empty:
            raise ValueError(f"LP-PDBBind CSV has no records assigned to {name!r}")

    # Keep the requested train/val/test membership and report other rows.
    excluded = ~membership.isin(splits.keys())
    print(f"LP-PDBBind records: {len(df):,}")
    print("Official partition sizes:", {name: len(frame) for name, frame in splits.items()})
    if excluded.any():
        action = "Retaining separately" if include_unassigned else "Excluding"
        print(f"{action} rows outside train/val/test:",
              membership[excluded].fillna("<missing>").value_counts().to_dict())

    # Support both existing notebook dataframes and CLI manifest paths.
    df_manifest = manifest if isinstance(manifest, pd.DataFrame) else pd.read_csv(manifest)

    # Reuse all previous ID validation, manifest matching, overlap checks,
    # recursive copying, path rewriting and split-manifest output.
    return prepare_lp_partitions(
        df_train=splits["train"],
        df_val=splits["val"],
        df_test=splits["test"],
        df_manifest=df_manifest,
        df_unassigned=df.loc[excluded].copy() if include_unassigned else None,
        source_root=source_root,
        output_root=output_root,
        dry_run=dry_run,
        allow_missing=allow_missing,
        lp_id_column=lp_id_column,
        skip_existing=skip_existing,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lp-csv",
        default="data/LP-PDBBind/dataset/LP_PDBBind.csv",
        help="Full LP-PDBBind CSV with the new_split column.",
    )
    parser.add_argument("--manifest", required=True, help="PDBBind2020 manifest CSV.")
    parser.add_argument("--lp-id-column", help="Column containing PDB IDs, or __index__; default auto-detects.")
    parser.add_argument("--source-root", default="data/PDBBind2020")
    parser.add_argument("--output-root")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-dir", help="Optional directory for full matching and missing-ID CSV reports, including in dry-run mode.")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Fast resume: verify existing original files by size/timestamp with bytewise fallback.")
    parser.add_argument("--include-unassigned", action="store_true",
                        help="Copy complexes outside train/val/test into LP_PDBBind_unassigned.")
    args = parser.parse_args()
    result = prepare_lp_pdbbind(
        lp_csv=args.lp_csv,
        manifest=args.manifest,
        source_root=args.source_root,
        output_root=args.output_root,
        dry_run=args.dry_run,
        allow_missing=args.allow_missing,
        lp_id_column=args.lp_id_column,
        include_unassigned=args.include_unassigned,
        skip_existing=args.skip_existing,
    )
    # A dry run still never copies or alters any complex. Only write these
    # diagnostic CSVs if a report directory is explicitly requested.
    if args.report_dir:
        report_dir = absolute_path(args.report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        result["summary"].to_csv(report_dir / "summary.csv", index_label="split")
        result["manifest_summary"].to_csv(report_dir / "manifest_summary.csv", index_label="split")
        for name, table in result["missing"].items():
            table.to_csv(report_dir / f"missing_{name}.csv", index=False)
        print(f"Saved coverage reports: {report_dir}")


if __name__ == "__main__":
    main()
