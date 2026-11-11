#!/usr/bin/env bash
set -euo pipefail

# Usage: bash combine_pymol.sh protein.pdb ligand.mol2 complex.pdb

[[ $# -eq 3 ]] || {
    echo "Usage: $0 protein.pdb ligand.mol2 complex.pdb" >&2
    exit 2
}

protein=$(realpath -- "$1")
ligand=$(realpath -- "$2")
output=$(realpath -m -- "$3")

[[ -s "$protein" && -s "$ligand" ]] || {
    echo "Missing or empty input" >&2
    exit 1
}

[[ "$output" != "$protein" && "$output" != "$ligand" ]] || {
    echo "Output must differ from inputs" >&2
    exit 1
}

PYMOL_BIN="${PYMOL_BIN:-pymol}"
command -v "$PYMOL_BIN" >/dev/null || {
    echo "PyMOL not found: $PYMOL_BIN" >&2
    exit 1
}

# Find an unused chain identifier for the ligand.
used=$(awk '/^(ATOM  |HETATM)/ {
    print substr($0,22,1)
}' "$protein" | sort -u)

chain=""
for candidate in {Z..A} {a..z} {0..9}; do
    if ! grep -Fxq "$candidate" <<< "$used"; then
        chain=$candidate
        break
    fi
done

[[ -n "$chain" ]] || {
    echo "No free ligand chain identifier" >&2
    exit 1
}

mkdir -p -- "$(dirname -- "$output")"

# Simple temporary filenames avoid PyMOL path-parsing problems.
work_dir=$(mktemp -d "$(dirname -- "$output")/.pymol.XXXXXX")
trap 'rm -rf -- "$work_dir"' EXIT

ln -s -- "$protein" "$work_dir/protein.pdb"
ln -s -- "$ligand" "$work_dir/ligand.mol2"

# Run native PyMOL commands directly.
(
    cd -- "$work_dir"

    "$PYMOL_BIN" -cqp <<EOF
load protein.pdb, receptor
load ligand.mol2, ligand
alter ligand, resn="LIG"
alter ligand, chain="$chain"
alter ligand, resi="1"
alter ligand, type="HETATM"
set pdb_retain_ids, 0
set pdb_conect_all, 1
create complex, receptor or ligand
save complex.pdb, complex, 1, pdb
quit
EOF
)

# Verify that both protein and ligand were written.
awk -v chain="$chain" '
    /^ATOM  / {protein++}
    /^HETATM/ &&
        substr($0,18,3)=="LIG" &&
        substr($0,22,1)==chain {ligand++}
    END {exit !(protein > 0 && ligand > 0)}
' "$work_dir/complex.pdb" || {
    echo "Complex creation failed" >&2
    exit 1
}

mv -f -- "$work_dir/complex.pdb" "$output"
echo "Created: $output (target ligand LIG:$chain:1)"