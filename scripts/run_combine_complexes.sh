DATA_DIR="/home/ductran.dhmt@gmail.com/LigPockInt/data/LP_PDBBind_test"

for complex_dir in "$DATA_DIR"/*/; do
    complex_id=$(basename "$complex_dir")

    bash scripts/combine_complexes.sh \
        "$complex_dir/${complex_id}_protein.pdb" \
        "$complex_dir/${complex_id}_ligand.mol2" \
        "$complex_dir/${complex_id}_complex.pdb" \
        || echo "Failed: $complex_id" >&2
done