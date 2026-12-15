#!/usr/bin/env bash
#bash scripts/plip.sh data/LP_PDBBind_test --resume
set -euo pipefail
shopt -s nullglob

DATA_DIR=""
RESUME=0

while (($#)); do
    case "$1" in
        --resume)
            RESUME=1
            ;;
        -h|--help)
            printf 'Usage: %s [DATA_DIR] [--resume]\n' "$0"
            exit 0
            ;;
        -*)
            printf 'Unknown option: %s\n' "$1" >&2
            exit 2
            ;;
        *)
            if [[ -n "$DATA_DIR" ]]; then
                printf 'Expected one data directory, got: %s\n' "$1" >&2
                exit 2
            fi
            DATA_DIR="$1"
            ;;
    esac
    shift
done

DATA_DIR="${DATA_DIR:-data/LP_PDBBind_test}"
PLIP_BIN="${PLIP_BIN:-plip}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Change this tag after changing the PLIP or Open Babel environment.
ENV_TAG="${ENV_TAG:-plip-env-v1}"

# Optional site ID, such as LIG:Z:1. Blank validates all detected sites.
TARGET_LIGAND="${TARGET_LIGAND:-}"

if [[ ! -d "$DATA_DIR" ]]; then
    printf 'Missing directory: %s\n' "$DATA_DIR" >&2
    exit 2
fi

for tool in "$PLIP_BIN" "$PYTHON_BIN" sha256sum flock; do
    if ! command -v "$tool" >/dev/null; then
        printf 'Missing command: %s\n' "$tool" >&2
        exit 2
    fi
done

DATA_DIR=$(cd -- "$DATA_DIR" && pwd)

# Prevent two batches from writing to the same dataset.
exec 9>"$DATA_DIR/.plip_batch.lock"
if ! flock -n 9; then
    printf 'Another batch is running in %s\n' "$DATA_DIR" >&2
    exit 2
fi

HELP_TEXT=$("$PLIP_BIN" -h 2>&1)
TOOL_KEY=$(
    printf '%s\n' "$ENV_TAG" "$HELP_TEXT" |
        sha256sum | cut -d' ' -f1
)
SUMMARY="$DATA_DIR/plip_summary.tsv"

printf 'complex_id\tstatus\tprepared_pdb\treport_xml\tn_sites\tn_interactions\tlog_path\n' \
    > "$SUMMARY"

hash_file() {
    sha256sum -- "$1" | cut -d' ' -f1
}

cache_ok() {
    (
        cd -- "$1"
        sha256sum -c SHA256SUMS >/dev/null 2>&1
    )
}

validate_report() {
    "$PYTHON_BIN" - "$1" "$TARGET_LIGAND" <<'PY'
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
target = sys.argv[2]

if root.tag != "report":
    raise ValueError("Unexpected XML root")

sites = root.findall("bindingsite")
if target:
    sites = [
        site for site in sites
        if ":".join(
            site.findtext(f"identifiers/{key}", "").strip()
            for key in ("hetid", "chain", "position")
        ) == target
    ]
    if len(sites) != 1:
        raise ValueError(f"Expected one site for {target}; found {len(sites)}")
elif not sites:
    raise ValueError("No ligand binding sites found")

interactions = [site.find("interactions") for site in sites]
if any(node is None for node in interactions):
    raise ValueError("Missing interactions element")

count = sum(len(group) for node in interactions for group in node)
print(f"{len(sites)}\t{count}")
PY
}

process_complex() {
    local folder="$1" id="$2"
    local source="$folder/${id}_complex.pdb"
    local source_key prep attempt generated
    local label_key labels previous counts

    STATUS=missing_complex
    PREPARED=""
    REPORT=""
    COUNTS=$'\t'
    LOG=""

    [[ -s "$source" ]] || return 0

    source_key=$(hash_file "$source")
    prep="$folder/plip/prepared/$source_key/$TOOL_KEY"
    mkdir -p -- "$prep"
    PREPARED="$prep/complex_H.pdb"

    # Stage 1: cache the protonated structure for this input and tool environment.
    if [[ -f "$prep/SHA256SUMS" ]]; then
        if ! cache_ok "$prep"; then
            STATUS=prepared_file_changed
            LOG="$prep/SHA256SUMS"
            return 0
        fi
    else
        attempt=$(mktemp -d "$prep/attempt.XXXXXX")
        LOG="$attempt/prepare.log"

        cp -- "$source" "$attempt/input.pdb"
        if [[ $(hash_file "$attempt/input.pdb") != "$source_key" ]]; then
            STATUS=input_changed
            return 0
        fi

        printf '%s\n' "$ENV_TAG" "$HELP_TEXT" > "$attempt/environment.txt"

        if ! "$PLIP_BIN" \
            -f "$attempt/input.pdb" \
            -o "$attempt" \
            -v --maxthreads 1 \
            > "$LOG" 2>&1; then
            STATUS=preparation_failed
            return 0
        fi

        generated="$attempt/input_protonated.pdb"
        if [[ ! -s "$generated" ]]; then
            STATUS=missing_protonated_pdb
            return 0
        fi

        cp -- "$generated" "$PREPARED"
        (
            cd -- "$prep"
            sha256sum complex_H.pdb > SHA256SUMS
        )
    fi

    # Stage 2: use the saved structure and keep results keyed by input and site.
    label_key=$(
        printf '%s\n' \
            "pipeline-v1" \
            "$(hash_file "$PREPARED")" \
            "$TOOL_KEY" \
            "$TARGET_LIGAND" |
            sha256sum | cut -d' ' -f1
    )
    labels="$folder/plip/labels/$label_key"
    mkdir -p -- "$labels"

    if (( RESUME )); then
        for previous in "$labels"/run.*; do
            [[ -d "$previous" ]] || continue

            if cache_ok "$previous" &&
                counts=$(validate_report "$previous/report.xml" 2>/dev/null); then
                STATUS=reused
                REPORT="$previous/report.xml"
                COUNTS="$counts"
                LOG="$previous/plip.log"
                return 0
            fi
        done
    fi

    attempt=$(mktemp -d "$labels/run.XXXXXX")
    LOG="$attempt/plip.log"
    printf '%s\n' "$ENV_TAG" "$HELP_TEXT" > "$attempt/environment.txt"

    if ! "$PLIP_BIN" \
        -f "$PREPARED" \
        -o "$attempt" \
        --nohydro \
        -v -t -x \
        --name report \
        --maxthreads 1 \
        > "$LOG" 2>&1; then
        STATUS=labeling_failed
        return 0
    fi

    if [[ ! -s "$attempt/report.xml" || ! -s "$attempt/report.txt" ]]; then
        STATUS=missing_reports
        return 0
    fi

    if ! counts=$(validate_report "$attempt/report.xml" 2>> "$LOG"); then
        STATUS=invalid_report
        return 0
    fi

    # Publish the checksum file after both reports pass validation.
    (
        cd -- "$attempt"
        sha256sum report.xml report.txt > SHA256SUMS.tmp
        mv -- SHA256SUMS.tmp SHA256SUMS
    )

    STATUS=completed
    REPORT="$attempt/report.xml"
    COUNTS="$counts"
}

completed=0
reused=0
failed=0
total=0

for folder in "$DATA_DIR"/*/; do
    folder="${folder%/}"
    id="${folder##*/}"

    [[ "$id" =~ ^[0-9][[:alnum:]]{3}$ ]] || continue

    total=$((total + 1))
    process_complex "$folder" "$id"

    # COUNTS contains the two tab-separated columns n_sites and n_interactions.
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$id" "$STATUS" "$PREPARED" "$REPORT" "$COUNTS" "$LOG" >> "$SUMMARY"
    printf '%s: %s\n' "$id" "$STATUS"

    case "$STATUS" in
        completed) completed=$((completed + 1));;
        reused) reused=$((reused + 1));;
        *) failed=$((failed + 1));;
    esac
done

printf 'Completed: %d | Reused: %d | Failed/missing: %d\n' "$completed" "$reused" "$failed"
printf 'Summary: %s\n' "$SUMMARY"

if (( total == 0 )); then
    printf 'No PDB-ID directories found\n' >&2
    exit 2
fi

[[ "$failed" -eq 0 ]]