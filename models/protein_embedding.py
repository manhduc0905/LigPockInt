"""Generate SaProt protein caches from a directory of protein structures.
    python -u models/protein_embedding.py \
    --input-dir data/LP-PDBBind/train \
    --output-dir data/LP-PDBBind/saprot_embeddings_v2/train \
    --saprot-model westlake-repl/SaProt_650M_AF2
"""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAPROT_ROOT = PROJECT_ROOT / "models" / "SaProt"
# Direct script execution puts models/ on sys.path. Add the repository root
# so the bundled model can be imported through models.SaProt.
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)


@contextmanager
def saprot_imports():
    """Give SaProt access to its own utils package during model inference."""
    # Both projects use the name `utils`. SaProt imports `utils.lr_scheduler`,
    # so it needs its package to take precedence over this project's utils.py.
    def loaded_utils():
        return [name for name in sys.modules if name == "utils" or name.startswith("utils.")]

    original = {name: sys.modules.pop(name) for name in loaded_utils()}
    sys.path.insert(0, str(SAPROT_ROOT))
    try:
        yield
    finally:
        # Restore the caller's import state even if Foldseek or SaProt fails.
        sys.path.remove(str(SAPROT_ROOT))
        for name in loaded_utils():
            del sys.modules[name]
        sys.modules.update(original)


def extract_sequences(pdb_path, foldseek_path):
    """Read one structure and validate the AA and 3Di token inputs by chain."""
    from models.SaProt.utils.foldseek_util import get_struc_seq

    structure = PDBParser(QUIET=True).get_structure("protein", str(pdb_path))
    if len(structure) != 1:
        raise ValueError("Expected a single-model protein PDB")
    # This PDB pass identifies protein chains. Foldseek determines token order.
    chain_ids = [chain.id for chain in next(iter(structure)) if any(
        is_aa(residue, standard=False) and "CA" in residue for residue in chain
    )]
    if not chain_ids:
        raise ValueError("No protein chains with CA atoms found")
    parsed = get_struc_seq(str(foldseek_path), str(pdb_path), chain_ids, plddt_mask=False)
    if not parsed or set(parsed) != set(chain_ids):
        raise ValueError(f"Foldseek chain mismatch: expected {chain_ids}, got {list(parsed or {})}")
    # One SaProt token combines an amino acid with its 3Di letter.
    for chain, (aa, structural, combined) in parsed.items():
        if not aa or len(aa) != len(structural) or combined != "".join(
            a + s.lower() for a, s in zip(aa, structural)
        ):
            raise ValueError(f"Invalid AA/3Di sequences in chain {chain!r}")
    return parsed


def embed_chains(parsed, model, tokenizer, device):
    """Generate one CPU embedding matrix per chain in the original token order."""
    chains = {}
    for chain_id, (aa, structural, combined) in parsed.items():
        # Check against the model limit rather than dropping excess residues.
        inputs = tokenizer(combined, return_tensors="pt", truncation=False)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        limit = getattr(model.model.config, "max_position_embeddings", None)
        if limit and inputs["input_ids"].shape[1] > limit:
            raise ValueError(f"Chain {chain_id!r} exceeds the configured model context; "
                             "use an explicit long-chain strategy instead of truncation")
        with torch.inference_mode():
            # SaProt's wrapper already removes BOS/EOS here. Do not slice again.
            embedding = model.get_hidden_states(inputs, reduction=None)[0]
        embedding = embedding.detach().cpu().clone().contiguous()
        # Training assumes a one-to-one correspondence between the saved AA
        # sequence and tensor rows. A mismatch must fail before saving.
        if embedding.ndim != 2 or embedding.shape[0] != len(aa):
            raise ValueError(f"Chain {chain_id!r}: {len(aa)} residues but "
                             f"embedding shape {tuple(embedding.shape)}")
        chains[chain_id] = {
            "sequence": aa,
            "foldseek_sequence": structural,
            "combined_sequence": combined,
            "embeddings": embedding,
        }
    return chains


def run_foldseek(executable, *args):
    result = subprocess.run(
        [str(executable), *(str(arg) for arg in args)],
        capture_output=True, text=True,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise RuntimeError(f"Foldseek {args[0]} failed: {' '.join(detail[-3:])}")


def read_database(path):
    """Read indexed AA or 3Di records from the bundled Foldseek database."""
    records = {}
    with path.open("rb") as data:
        for line in path.with_suffix(path.suffix + ".index").read_text().splitlines():
            key, offset, length = map(int, line.split()[:3])
            data.seek(offset)
            raw = data.read(length)
            if len(raw) != length or key in records:
                raise ValueError(f"Invalid Foldseek index record for key {key}")
            records[key] = raw.rstrip(b"\x00\r\n").decode("ascii")
    return records


def map_exported_chain(original_chain, exported_pdb, expected_rows, tolerance=0.02):
    """Match Foldseek's exported Cα positions to original PDB residue identities."""
    parser = PDBParser(QUIET=True)
    (model,) = list(parser.get_structure("export", str(exported_pdb)).get_models())
    (chain,) = list(model)
    residues = list(chain)
    if len(residues) != expected_rows or any("CA" not in res for res in residues):
        raise ValueError("Expected one exported Cα position per embedding row")

    candidates = [
        (order, res, atom)
        for order, res in enumerate(original_chain.get_unpacked_list())
        for atom in res.get_unpacked_list()
        if atom.get_name() == "CA" and np.isfinite(atom.coord).all()
    ]
    if not candidates:
        raise ValueError("Original chain has no finite Cα coordinates")

    xyz = np.stack([atom.coord for _, _, atom in candidates])
    residue_ids, positions = [], []
    previous_order = -1
    used_residues = set()
    for row, residue in enumerate(residues):
        # Match by coordinates so modified residues keep their original names.
        # Reject ties and repeated matches instead of guessing a residue ID.
        matches = np.flatnonzero(np.linalg.norm(xyz - residue["CA"].coord, axis=1) <= tolerance)
        if len(matches) != 1:
            raise ValueError(f"Embedding row {row}: expected one Cα match, found {len(matches)}")
        order, source_residue, atom = candidates[int(matches[0])]
        if order <= previous_order or source_residue.id in used_residues:
            raise ValueError(f"Embedding row {row}: repeated or out-of-order PDB residue")
        previous_order = order
        used_residues.add(source_residue.id)
        hetero_flag, number, insertion_code = source_residue.id
        residue_ids.append({
            "chain_id": original_chain.id,
            "hetero_flag": hetero_flag,
            "residue_number": int(number),
            "insertion_code": insertion_code,
            "residue_name": source_residue.get_resname().strip(),
            "altloc": atom.get_altloc(),
        })
        positions.append(atom.coord)

    return {
        "residue_ids": residue_ids,
        "ca_positions": torch.tensor(np.stack(positions), dtype=torch.float32),
        "ca_valid": torch.ones(expected_rows, dtype=torch.bool),
    }


def map_chains(pdb_path, foldseek_path, chains):
    """Build and export one complete Foldseek coordinate database per chain."""
    parser = PDBParser(QUIET=True)
    (original,) = list(parser.get_structure("source", str(pdb_path)).get_models())

    # Keep the original PDB columns, including modified residues, alternate
    # locations and insertion codes. Rewriting the structure can change what
    # Foldseek reads. A single-chain input can be passed through directly.
    records = pdb_path.read_bytes().splitlines() if len(original) > 1 else None
    mapped = {}
    with TemporaryDirectory(prefix="saprot-map-") as temporary:
        work = Path(temporary)
        for position, (chain_id, chain) in enumerate(chains.items()):
            if chain_id not in original:
                raise ValueError(f"Chain {chain_id!r} is absent from the source PDB")
            chain_work = work / str(position)
            chain_work.mkdir()
            chain_pdb = pdb_path
            if records is not None:
                chain_byte = chain_id.encode("ascii")
                chain_records = [
                    line for line in records
                    if line.startswith((b"ATOM  ", b"HETATM", b"TER   "))
                    and line[21:22] == chain_byte
                ]
                if not chain_records:
                    raise ValueError(f"No PDB records for chain {chain_id!r}")
                chain_pdb = chain_work / "input.pdb"
                chain_pdb.write_bytes(b"\n".join(chain_records + [b"END", b""]))

            # The bundled createsubdb can copy the sequence without its _ca
            # database. Build each chain directly so convert2pdb can read both.
            db = chain_work / "db"
            run_foldseek(foldseek_path, "createdb", chain_pdb, db,
                         "--chain-name-mode", 1, "--coord-store-mode", 1, "--threads", 1)
            aa_records = read_database(db)
            ss_records = read_database(chain_work / "db_ss")
            if len(aa_records) != 1 or aa_records.keys() != ss_records.keys():
                raise ValueError(f"Chain {chain_id!r}: expected one Foldseek AA/3Di entry")
            key = next(iter(aa_records))
            aa = chain["sequence"]
            ss = chain["foldseek_sequence"]
            n = len(aa)
            if (
                n == 0 or chain["embeddings"].ndim != 2 or len(chain["embeddings"]) != n
                or aa_records.get(key) != aa or ss_records.get(key, "").upper() != ss.upper()
                or len(ss) != n
                or chain["combined_sequence"] != "".join(a + s.lower() for a, s in zip(aa, ss))
            ):
                raise ValueError(f"Chain {chain_id!r}: Foldseek AA/3Di differs from embedding input")

            export_pdb = chain_work / "export.pdb"
            run_foldseek(foldseek_path, "convert2pdb", db, export_pdb)
            try:
                metadata = map_exported_chain(original[chain_id], export_pdb, n)
            except ValueError as exc:
                raise ValueError(f"Chain {chain_id!r}: {exc}") from exc
            mapped[chain_id] = {**chain, **metadata}

    return mapped


def save_tensors(path, payload):
    """Publish the cache only after its complete tensor payload has been saved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_batch(args):
    data_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    foldseek_path = args.foldseek_path.expanduser().resolve()
    embeddings_only = args.embeddings_only
    complex_ids = set(args.complex_id)
    reuse_dir = args.reuse_embedding_dir
    if reuse_dir is not None:
        reuse_dir = reuse_dir.expanduser().resolve()
        if not reuse_dir.is_dir() or reuse_dir == output_dir:
            raise ValueError("--reuse-embedding-dir must exist and differ from --output-dir")
    if not data_dir.is_dir():
        raise NotADirectoryError(data_dir)
    if not foldseek_path.is_file() or not os.access(foldseek_path, os.X_OK):
        raise ValueError(f"Foldseek is missing or not executable: {foldseek_path}")

    files = sorted(
        path for path in data_dir.rglob(args.pdb_pattern)
        if path.is_file() and path.suffix.lower() in {".pdb", ".ent"}
        and (not complex_ids or path.stem.removesuffix("_protein") in complex_ids)
    )
    if complex_ids:
        missing = complex_ids - {path.stem.removesuffix("_protein") for path in files}
        if missing:
            raise FileNotFoundError(f"Missing protein PDBs under {data_dir}: {', '.join(sorted(missing))}")
    if not files:
        raise FileNotFoundError(f"No matching protein structures under {data_dir}")

    model_id = None
    if reuse_dir is None:
        # Load one model and tokenizer for the whole run. Eval mode disables
        # dropout so fresh embeddings can be compared with the old cache.
        from models.SaProt.model.saprot.base import SaprotBaseModel
        from transformers import EsmTokenizer

        model_path = Path(args.saprot_model).expanduser()
        model_id = str(model_path.resolve()) if model_path.is_dir() else args.saprot_model
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        logger.info("Loading %s on %s", model_id, device)
        model = SaprotBaseModel(task="base", config_path=model_id, load_pretrained=True).to(device)
        model.eval()
        tokenizer = EsmTokenizer.from_pretrained(model_id)
    else:
        logger.info("Backfilling %d existing SaProt caches from %s", len(files), reuse_dir)

    format_version = 1 if embeddings_only else 2
    index = {"format_version": format_version, "model_id": model_id, "data_root": str(data_dir),
             "plddt_mask": False, "torch_version": str(torch.__version__),
             "structures": {}, "failures": {}}
    for number, pdb_path in enumerate(files, 1):
        key = str(pdb_path.relative_to(data_dir))
        try:
            pdb_bytes = pdb_path.read_bytes()
            pdb_digest = hashlib.sha256(pdb_bytes).hexdigest()
            if reuse_dir is not None:
                payload = torch.load((reuse_dir / key).with_suffix(".pt"),
                                     map_location="cpu", weights_only=True)
                if payload.get("plddt_mask") is not False:
                    raise ValueError("Backfill requires a cache made with plddt_mask=False")
                recorded = Path(payload["protein_path"]).expanduser()
                if payload.get("protein_sha256") not in (None, pdb_digest):
                    raise ValueError("Source PDB hash differs from the cached input")
                if recorded.resolve() != pdb_path.resolve() and recorded.is_file():
                    if recorded.read_bytes() != pdb_bytes:
                        raise ValueError("Local protein PDB differs from the cached input file")
                if set(payload["chain_order"]) != set(payload["chains"]) or len(
                    payload["chain_order"]
                ) != len(payload["chains"]):
                    raise ValueError("Invalid saved chain order")
                chains = {c: payload["chains"][c] for c in payload["chain_order"]}
            else:
                parsed = extract_sequences(pdb_path, foldseek_path)
                chains = embed_chains(parsed, model, tokenizer, device)
                payload = {"model_id": model_id, "plddt_mask": False}

            # Reproduction stops at the original AA/3Di and embedding fields.
            # For v2, attach residue IDs and Cα rows only after verification.
            if not embeddings_only:
                chains = map_chains(pdb_path, foldseek_path, chains)
            output_path = (output_dir / key).with_suffix(".pt")
            payload.update(format_version=format_version, protein_path=str(pdb_path), protein_sha256=pdb_digest,
                           chain_order=list(chains), chains=chains)
            save_tensors(output_path, payload)
            index["model_id"] = index["model_id"] or payload.get("model_id")
            index["structures"][key] = {
                "protein_path": str(pdb_path), "tensor_path": str(output_path),
                "chain_order": list(chains),
                "embedding_shapes": {c: list(v["embeddings"].shape) for c, v in chains.items()},
            }
            logger.info("[%d/%d] Saved %s", number, len(files), output_path)
        except Exception as error:
            index["failures"][key] = f"{type(error).__name__}: {error}"
            logger.exception("Failed: %s", key)

    output_dir.mkdir(parents=True, exist_ok=True)
    # A pilot records just the requested IDs and leaves the full index intact.
    index_path = output_dir / ("index.pilot.json" if complex_ids else "index.json")
    with index_path.open("w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2)
        handle.write("\n")
    logger.info("Saved %d/%d structures; index: %s", len(index["structures"]), len(files), index_path)
    if not index["structures"]:
        raise RuntimeError("No embedding files were saved; inspect the JSON index and the logs")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="Root containing protein PDB files.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Destination for embedding caches.")
    parser.add_argument("--foldseek-path", type=Path, default=SAPROT_ROOT / "bin" / "foldseek")
    parser.add_argument("--saprot-model", default="westlake-repl/SaProt_650M_PDB",
                        help="Model ID or a local directory. Set this to match your existing caches.")
    parser.add_argument("--device", help="Torch device. Defaults to CUDA when available, otherwise CPU.")
    parser.add_argument("--pdb-pattern", default="*_protein.pdb", help="Recursive input glob.")
    parser.add_argument("--complex-id", action="append", default=[], help="Repeat to select several IDs.")
    parser.add_argument("--embeddings-only", action="store_true",
                        help="Write format V1 without residue IDs or Cα coordinates.")
    parser.add_argument("--reuse-embedding-dir", type=Path,
                        help="Backfill residue IDs and Cα coordinates into existing embeddings.")
    args = parser.parse_args()
    if args.embeddings_only and args.reuse_embedding_dir is not None:
        parser.error("--embeddings-only and --reuse-embedding-dir are mutually exclusive.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    scope = nullcontext() if args.reuse_embedding_dir is not None else saprot_imports()
    with scope:
        index = run_batch(args)
    return int(bool(index["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
