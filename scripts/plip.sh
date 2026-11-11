#!/usr/bin/env bash

#bash scripts/plip.sh data/dummy_data
set -euo pipefail
shopt -s nullglob

DATA_DIR="${1:-data/dummy_data}"
PLIP_BIN="${PLIP_BIN:-plip}"

[[ -d "$DATA_DIR" ]] || {
    echo "Missing directory: $DATA_DIR" >&2
    exit 2
}

command -v "$PLIP_BIN" >/dev/null || {
    echo "PLIP not found: $PLIP_BIN" >&2
    exit 2
}

DATA_DIR=$(cd -- "$DATA_DIR" && pwd)
summary="$DATA_DIR/plip_summary.tsv"

printf 'complex_id\tstatus\toutput_dir\n' > "$summary"

completed=0
failed=0
missing=0

for complex_dir in "$DATA_DIR"/*/; do
    complex_id=$(basename -- "$complex_dir")

    # Process only PDB-ID directories.
    [[ "$complex_id" =~ ^[0-9][[:alnum:]]{3}$ ]] || continue

    complex_file="$complex_dir/${complex_id}_complex.pdb"

    if [[ ! -s "$complex_file" ]]; then
        echo "MISSING: $complex_file" >&2
        printf '%s\tmissing_complex\t\n' "$complex_id" >> "$summary"
        missing=$((missing + 1))
        continue
    fi

    # Preserve previous runs and avoid mistaking stale reports for new ones.
    mkdir -p -- "$complex_dir/plip"
    run_dir=$(mktemp -d "$complex_dir/plip/run.XXXXXX")

    echo "Processing: $complex_id"

    if "$PLIP_BIN" \
        -f "$complex_file" \
        -o "$run_dir" \
        -v -t -x \
        --name report \
        --maxthreads 1 \
        > "$run_dir/plip.log" 2>&1 \
        && [[ -s "$run_dir/report.xml" && -s "$run_dir/report.txt" ]]; then

        printf '%s\tcompleted\t%s\n' \
            "$complex_id" "$run_dir" >> "$summary"

        completed=$((completed + 1))
        echo "  Reports: $run_dir"
    else
        printf '%s\tfailed\t%s\n' \
            "$complex_id" "$run_dir" >> "$summary"

        failed=$((failed + 1))
        echo "  FAILED: inspect $run_dir/plip.log" >&2
    fi
done

echo "Completed: $completed | Failed: $failed | Missing: $missing"
echo "Summary: $summary"

[[ $((completed + failed + missing)) -gt 0 ]] || {
    echo "No PDB-ID directories found" >&2
    exit 2
}

[[ $failed -eq 0 && $missing -eq 0 ]]