import os

import torch
from torch import nn
import torch.nn.functional as F

from models.protein_encoder import ProteinAdapter, pack_saprot
from models.ligand_encoder import LigandAdapter

from utils.utils import P_TYPES

class ConcatRegressionHead(nn.Module):
    """Map pair features [..., input_dim] to one distance per pair."""

    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, pair_features):
        return self.net(pair_features).squeeze(-1)


class SimilarityDistanceHead(nn.Module):
    def __init__(self, mode="cosine", hidden_dim=32):
        super().__init__()
        if mode not in {"cosine", "dot"}:
            raise ValueError("mode must be 'cosine' or 'dot'")

        self.mode = mode
        self.regression_head = ConcatRegressionHead(
            input_dim=1,
            hidden_dim=hidden_dim,
        )

    def forward(self, protein, ligand):
        # protein: [R, D], ligand: [P, D]
        if self.mode == "cosine":
            protein = F.normalize(protein, dim=-1)
            ligand = F.normalize(ligand, dim=-1)

        similarity = protein @ ligand.T  # [R, P]
        if self.mode == "dot":
            similarity = similarity / protein.shape[-1] ** 0.5

        return self.regression_head(similarity.unsqueeze(-1))  # [R, P]


class ProximityModel(nn.Module):
    def __init__(
        self,
        protein_dim,
        num_pharm_types,
        token_dim=128,
        hidden_dim=128,
        pair_mode="concat",
        head_dim=32,
    ):
        super().__init__()
        if pair_mode not in {"concat", "cosine", "dot"}:
            raise ValueError("pair_mode must be 'concat', 'cosine', or 'dot'")

        self.pair_mode = pair_mode
        self.protein_adapter = ProteinAdapter(
            protein_dim=protein_dim, d=token_dim
        )
        self.ligand_adapter = LigandAdapter(
            num_pharm_types=num_pharm_types, d=token_dim
        )

        if pair_mode == "concat":
            self.pair_mlp = nn.Sequential(
                nn.Linear(2 * token_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            self.regression_head = ConcatRegressionHead(
                input_dim=hidden_dim,
                hidden_dim=head_dim,
            )
        else:
            self.similarity_head = SimilarityDistanceHead(
                mode=pair_mode,
                hidden_dim=head_dim,
            )

    def forward(self, protein_embeddings, ligand_features):
        if isinstance(protein_embeddings, dict):
            protein_embeddings = protein_embeddings["embeddings"]

        protein = self.protein_adapter(protein_embeddings)["tokens"]  # [R, D]
        ligand = self.ligand_adapter(
            pharm_types=ligand_features['pharm_types'],
            pharm_positions=ligand_features['pharm_positions'],
            pharm_directions=ligand_features['pharm_directions'],
            surface=ligand_features['surface'],
            electrostatics=ligand_features['electrostatics'],
            atom_positions=ligand_features['atom_positions'],
            partial_charges=ligand_features['partial_charges'],
        )["tokens"]      # [P, D]

        if self.pair_mode != "concat":
            return self.similarity_head(protein, ligand)

        protein_pairs = protein[:, None, :].expand(-1, len(ligand), -1)
        ligand_pairs = ligand[None, :, :].expand(len(protein), -1, -1)

        pairs = torch.cat([protein_pairs, ligand_pairs], dim=-1)
        pair_hidden = self.pair_mlp(pairs)        # [R, P, H]
        return self.regression_head(pair_hidden)  # [R, P]
    

class PairInteractionHead(nn.Module):
    """Score each residue–pharmacophore pair for four contact types."""

    # Keep this channel order synchronized with the pair label cache.
    interaction_types = ("HBOND", "HYDROPHOBIC", "SALT_BRIDGE", "PI_STACK")

    def __init__(self, token_dim=128, hidden_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * token_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(self.interaction_types)),
        )

    def forward(self, protein_tokens, ligand_tokens):
        """Map [R, D] and [P, D] tokens to raw logits [R, P, 4]."""
        n_residues = protein_tokens.shape[0]
        n_features = ligand_tokens.shape[0]

        # Broadcast the residue and feature axes to form every possible pair.
        protein_pairs = protein_tokens[:, None, :].expand(-1, n_features, -1)
        ligand_pairs = ligand_tokens[None, :, :].expand(n_residues, -1, -1)
        pairs = torch.cat((protein_pairs, ligand_pairs), dim=-1)  # [R, P, 2D]

        # BCEWithLogitsLoss applies the sigmoid internally.
        return self.mlp(pairs)
    
class PairInteractionModel(nn.Module):
    """Adapt cached SaProt and SMILES-derived ShEPhERD inputs before scoring."""

    def __init__(self, protein_dim, num_pharm_types, token_dim=128, hidden_dim=128):
        super().__init__()
        self.protein_adapter = ProteinAdapter(protein_dim=protein_dim, d=token_dim)
        self.ligand_adapter = LigandAdapter(num_pharm_types=num_pharm_types, d=token_dim)
        self.head = PairInteractionHead(token_dim=token_dim, hidden_dim=hidden_dim)

    def forward(self, protein_embeddings, ligand_features):
        protein_tokens = self.protein_adapter(protein_embeddings)["tokens"]  # [R, D]
        ligand_tokens = self.ligand_adapter(
            pharm_types=ligand_features['pharm_types'],
            pharm_positions=ligand_features['pharm_positions'],
            pharm_directions=ligand_features['pharm_directions'],
            surface=ligand_features['surface'],
            electrostatics=ligand_features['electrostatics'],
            atom_positions=ligand_features['atom_positions'],
            partial_charges=ligand_features['partial_charges'],
        )["tokens"]  
        return self.head(protein_tokens, ligand_tokens)


class InteractionAlignmentHead(nn.Module):
    """Learn one normalized cross-modal space for each PLIP interaction type."""

    interaction_types = ("HBOND", "HYDROPHOBIC", "SALT_BRIDGE", "PI_STACK")

    def __init__(self, token_dim=128, alignment_dim=32):
        super().__init__()
        if type(alignment_dim) is not int or alignment_dim < 1:
            raise ValueError("alignment_dim must be a positive integer")

        # Each channel learns its own protein and ligand projection.
        self.protein_projections = nn.ModuleList([
            nn.Linear(token_dim, alignment_dim, bias=False)
            for _ in self.interaction_types
        ])
        self.ligand_projections = nn.ModuleList([
            nn.Linear(token_dim, alignment_dim, bias=False)
            for _ in self.interaction_types
        ])

    def forward(self, protein_tokens, ligand_tokens):
        # [R, K, A] and [P, K, A], where A is the alignment dimension.
        protein = F.normalize(torch.stack([
            layer(protein_tokens) for layer in self.protein_projections
        ], dim=1), dim=-1)
        ligand = F.normalize(torch.stack([
            layer(ligand_tokens) for layer in self.ligand_projections
        ], dim=1), dim=-1)

        # Separate cosine similarity matrix for every interaction channel.
        scores = torch.einsum("rka,pka->rpk", protein, ligand)
        return scores, protein, ligand

class LigandConditionedSiteHead(nn.Module):
    """Predict one interaction-site logit for every protein residue."""

    def __init__(self, token_dim=128, hidden_dim=128, dropout=0.1):
        super().__init__()

        # Extract ligand-conditioned residue representations.
        self.mlp = nn.Sequential(
            nn.Linear(2 * token_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Predict one interaction-site logit per residue.
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        protein_tokens,
        ligand_tokens,
        *,
        return_embedding=False,
    ):
        """Transform protein [R, D] and ligand [P, D] into logits [R]."""

        if protein_tokens.ndim != 2 or ligand_tokens.ndim != 2:
            raise ValueError("Expected token matrices [R, D] and [P, D]")

        if not len(protein_tokens) or not len(ligand_tokens):
            raise ValueError("Expected at least one residue and pharmacophore")

        if protein_tokens.shape[-1] != ligand_tokens.shape[-1]:
            raise ValueError("Protein and ligand token dimensions disagree")

        # Aggregate pharmacophore tokens into a ligand context.
        ligand_context = ligand_tokens.mean(
            dim=0, keepdim=True
        )  # [1, D]

        # Supply the same ligand context to every residue.
        ligand_context = ligand_context.expand(
            len(protein_tokens), -1
        )  # [R, D]

        # Construct ligand-conditioned residue features.
        site_features = torch.cat(
            (protein_tokens, ligand_context), dim=-1
        )  # [R, 2D]

        # Execute both hidden layers before the final dropout.
        site_embedding = self.mlp[:-1](site_features)  # [R, H]

        # Apply final dropout and predict one logit per residue.
        logits = self.classifier(
            self.mlp[-1](site_embedding)
        ).squeeze(-1)  # [R]

        return (logits, site_embedding) if return_embedding else logits

class PairSiteInteractionModel(PairInteractionModel):
    """Share the existing adapters and pair head with a dedicated site branch."""

    def __init__(
        self, protein_dim, num_pharm_types, token_dim=128, hidden_dim=128,
        site_hidden_dim=None, site_dropout=0.1, alignment_dim=None,
    ):
        super().__init__(
            protein_dim=protein_dim,
            num_pharm_types=num_pharm_types,
            token_dim=token_dim,
            hidden_dim=hidden_dim,
        )

        # The original PairInteractionModel has a standalone pair-scoring
        # module. Also accept the name pair_head used in some project versions.
        if isinstance(getattr(self, "head", None), nn.Module):
            self._pair_head_name = "head"
        elif isinstance(getattr(self, "pair_head", None), nn.Module):
            self._pair_head_name = "pair_head"
        else:
            raise AttributeError(
                "PairInteractionModel must expose its pair-scoring module as head or pair_head"
            )

        self.site_head = LigandConditionedSiteHead(
            token_dim=token_dim,
            hidden_dim=hidden_dim if site_hidden_dim is None else site_hidden_dim,
            dropout=site_dropout,
        )
        # Keep old checkpoints compatible when alignment is disabled.
        self.alignment_head = (
            InteractionAlignmentHead(token_dim, alignment_dim)
            if alignment_dim is not None else None
        )

    def forward(self, protein_embeddings, ligand_features, *, return_embeddings=False):
        # Encode the inputs once. Gradients from both branches update the
        # shared adapters, while each head has its own prediction parameters.
        protein_tokens = self.protein_adapter(protein_embeddings)["tokens"]
        ligand_tokens = self.ligand_adapter(**ligand_features)["tokens"]

        pair_head = getattr(self, self._pair_head_name)
        pair_logits = pair_head(protein_tokens, ligand_tokens)
        site_logits, site_embeddings = self.site_head(
            protein_tokens, ligand_tokens, return_embedding=True
        )
        output = {
            "pair_logits": pair_logits,  # [R, P, K]
            "site_logits": site_logits,  # [R]
        }
        if return_embeddings:
            output.update(
                protein_tokens=protein_tokens,  # [R, D]
                ligand_tokens=ligand_tokens,  # [P, D]
                site_embeddings=site_embeddings,  # [R, H]
            )
        if self.alignment_head is not None:
            scores, aligned_protein, aligned_ligand = self.alignment_head(
                protein_tokens, ligand_tokens,
            )
            output["alignment_scores"] = scores  # [R, P, K], raw cosine values
            if return_embeddings:
                output.update(
                    protein_alignment_tokens=aligned_protein,  # [R, K, A]
                    ligand_alignment_tokens=aligned_ligand,  # [P, K, A]
                )
        return output

if __name__ == '__main__':
    #print(os.getcwd())

    # model = ProximityModel(
    #     protein_dim = 1280,
    #     num_pharm_types = len(P_TYPES),
    #     pair_mode = 'concat',
    # )
    model = PairInteractionModel(
        protein_dim = 1280, 
        num_pharm_types = len(P_TYPES)
    )

    protein_emb = torch.load('data/dummy_data/saprot_embeddings_v2/1a0q/1a0q_protein.pt') # ["chains"] #[residues, 1280]
    protein_emb = pack_saprot(protein_emb)
    #print(protein_emb)
    ligand_feats = torch.load('data/dummy_data/shepherd_embeddings_v2/1a0q/1a0q_ligand.pt')
    # print(ligand_feats)
    # print(protein_emb)
    # print("Type:", type(protein_emb))
    # print("Content:", protein_emb)
    # print(protein_emb["chains"]["L"]["embeddings"].shape)

    if isinstance(protein_emb, dict):
        if "chains" in protein_emb:
            # Raw SaProt checkpoint. Pack chains in saved residue order.
            protein_emb = pack_saprot(protein_emb)["embeddings"]
        elif "embeddings" in protein_emb:
            protein_emb = protein_emb["embeddings"]
        elif "protein_embeddings" in protein_emb:
            protein_emb = protein_emb["protein_embeddings"]
        else:
            raise ValueError(f"Unexpected protein input keys: {list(protein_emb)}")

    print("Protein input:", type(protein_emb).__name__, tuple(protein_emb.shape))
    
    output = model(protein_emb, ligand_feats)
    print(output.shape)
    print(output)


