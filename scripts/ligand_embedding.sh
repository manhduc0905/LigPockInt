# python -u models/ligand_embedding.py \
#   --mode export-smiles \
#   --input-dir data/LP_PDBBind_test \
#   --output-dir data/LP_PDBBind_test

python -u models/ligand_embedding.py \
  --mode smiles \
  --input-dir data/LP_PDBBind_test \
  --output-dir data/LP_PDBBind_test/shepherd_embeddings/