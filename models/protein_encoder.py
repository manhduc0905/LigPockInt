import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ProteinAdapter(nn.Module):
    def __init__(self, protein_dim=1280, d=128, dropout=0.1):
        super().__init__()
        self.protein_dim = protein_dim

        self.projection = nn.Sequential(
            nn.LayerNorm(protein_dim),
            nn.Linear(protein_dim, d),
        )

        self.refinement = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
        )

        self.output_norm = nn.LayerNorm(d)

    def forward(self, embeddings, positions=None):
        """
        embeddings: [N, protein_dim]
        positions:  optional aligned CA coordinates [N, 3]
        """
        weight = self.projection[1].weight

        embeddings = torch.as_tensor(
            embeddings,
            device=weight.device,
            dtype=weight.dtype,
        )

        if (
            embeddings.ndim != 2
            or embeddings.shape[0] == 0
            or embeddings.shape[1] != self.protein_dim
        ):
            raise ValueError(
                f"Expected embeddings [N>0, {self.protein_dim}]"
            )

        if not torch.isfinite(embeddings).all():
            raise ValueError("Embeddings contain nonfinite values")

        if positions is not None:
            positions = torch.as_tensor(
                positions,
                device=weight.device,
                dtype=weight.dtype,
            )

            if positions.shape != (len(embeddings), 3):
                raise ValueError(
                    "CA positions must align with embeddings: [N, 3]"
                )

            if not torch.isfinite(positions).all():
                raise ValueError("Coordinates contain nonfinite values")

        projected = self.projection(embeddings)

        tokens = self.output_norm(
            projected + self.refinement(projected)
        )

        return {
            "tokens": tokens,
            "positions": positions,
        }


def pack_saprot(payload):
    """Combine saved chain embeddings while retaining chain boundaries."""
    chains = payload["chains"]
    order = list(payload.get("chain_order", chains))

    if (
        not order
        or len(order) != len(set(order))
        or set(order) != set(chains)
    ):
        raise ValueError(
            "chain_order must contain every chain exactly once"
        )

    matrices = []
    chain_indices = []
    local_indices = []
    slices = {}
    offset = 0
    dim = None

    for index, chain_id in enumerate(order):
        chain = chains[chain_id]
        matrix = chain["embeddings"]

        if (
            matrix.ndim != 2
            or len(matrix) == 0
            or len(matrix) != len(chain["sequence"])
        ):
            raise ValueError(
                f"Chain {chain_id!r}: sequence/embedding mismatch"
            )

        if dim is not None and matrix.shape[1] != dim:
            raise ValueError("Chains have different embedding dimensions")

        dim = matrix.shape[1]
        matrices.append(matrix)

        chain_indices.append(
            torch.full(
                (len(matrix),),
                index,
                dtype=torch.long,
                device=matrix.device,
            )
        )

        local_indices.append(
            torch.arange(len(matrix), device=matrix.device)
        )

        slices[chain_id] = (offset, offset + len(matrix))
        offset += len(matrix)

    return {
        "embeddings": torch.cat(matrices, dim=0),
        "chain_index": torch.cat(chain_indices),
        "sequence_index": torch.cat(local_indices),
        "chain_order": order,
        "chain_slices": slices,
    }

if __name__ == '__main__':
    saved = torch.load(
        "data/dummy_data/saprot_embeddings/1a0q/1a0q_protein.pt",
        map_location="cpu",
        weights_only=True,
    )
    print(saved.keys())

    protein = pack_saprot(saved)

    adapter = ProteinAdapter(
        protein_dim=protein["embeddings"].shape[-1],
        d=128,  # Match your ligand adapter.
    ).to(device)

    output = adapter(protein["embeddings"])

    protein_tokens = output["tokens"]

    print("Protein tokens:", protein_tokens.shape)
    print("Chain boundaries:", protein["chain_slices"])