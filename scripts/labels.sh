python -u -m scripts.generate_labels \
  --input-dir data/LP_PDBBind_test \
  --protein-cache-dir data/LP_PDBBind_test/saprot_embeddings \
  --output-dir data/LP_PDBBind_test/pair_labels_v5_unified \
  --resume

# python -u -m scripts.generate_labels \
#   --config configs/config.yaml \
#   --complex-id 1a0q \
#   --output-dir data/dummy_data_3000/pair_labels_v5_parity \
#   --resume