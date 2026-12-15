"""Geometry-first model. Uses the existing protein and ligand adapters directly."""

import math
import torch
from torch import nn
import torch.nn.functional as F

from utils.interaction_vocab import INTERACTION_TYPES, FEATURE_FOR_INTERACTION
from models.protein_encoder import ProteinAdapter
from models.ligand_encoder import LigandAdapter
from models.trigonometry import TrigonometryRefinement
from models.orientation_distribution import orientation_context, spherical_bins


class SharedInteractionSpace(nn.Module):
    """A common latent coordinate system for nodes, edges and relation types.

    Separate modality projections are allowed; their OUTPUT space is shared.
    Geometry inputs are unconstrained; final relation and edge vectors are normalized in D.
    No PLIP labels, bound ligand coordinates or interaction-type IDs enter
    the forward pass.
    """
    def __init__(self, token_dim, hidden_dim, pharm_classes, interaction_types, dropout, rich_edges=False):
        super().__init__()
        self.interaction_types = tuple(interaction_types)
        self.residue_projection = nn.Linear(token_dim, token_dim)
        self.pharmacophore_projection = nn.Linear(token_dim, token_dim)
        self.edge_projection = nn.Sequential(
            nn.Linear(hidden_dim + pharm_classes + token_dim, token_dim),
            nn.LayerNorm(token_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(token_dim, token_dim),
        )
        # Separate endpoint transforms are equivalent to concatenating them
        # before the first linear layer, without broadcasting a large tensor.
        self.edge_residue = nn.Linear(token_dim, token_dim, bias=False) if rich_edges else None
        self.edge_pharm = nn.Linear(token_dim, token_dim, bias=False) if rich_edges else None
        # One learned prototype per relation, not a projection per relation.
        self.relation_embeddings = nn.Parameter(
            torch.randn(len(self.interaction_types), token_dim) / math.sqrt(token_dim)
        )
        self.relation_bias = nn.Parameter(torch.zeros(len(self.interaction_types)))
        self.logit_scale = 10.0

    def encode_edges(self, pair_hidden, distance_probs, residues, pharmacophores):
        compatibility = (residues[:, None] * pharmacophores[None, :]) * residues.shape[-1]
        inputs = torch.cat((pair_hidden, distance_probs, compatibility), dim=-1)
        if self.edge_residue is None:
            return self.edge_projection(inputs)
        hidden = (self.edge_projection[0](inputs)
                  + self.edge_residue(residues)[:, None]
                  + self.edge_pharm(pharmacophores)[None, :])
        return self.edge_projection[1:](hidden)

    def encode_nodes(self, residues, pharmacophores):
        # Working geometry features retain their original scale.
        return self.residue_projection(residues), self.pharmacophore_projection(pharmacophores)



def cap_context_scale(context, tokens):
    """Bound context magnitude without normalizing the original tokens."""
    ratio = tokens.norm(dim=-1, keepdim=True) / context.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return context * ratio.clamp(max=1.0)


class SharedCrossAttention(nn.Module):
    """Single-head cosine cross-attention in the existing shared D-space.

    Queries and keys are normalized for cosine scoring; values retain their scale.
    No new Q/K/V matrices or feed-forward transformer blocks are needed.
    The global relation prototypes are read, not overwritten per complex.
    """

    def __init__(self, options):
        super().__init__()
        self.options = options
        self.temperature = self.options["temperature"]
        self.dropout = nn.Dropout(self.options["dropout"])
        initial = self.options["initial_gate"]
        logit = math.log(initial / (1.0 - initial))

        # A trainable residual gate per direction. Only enabled pathways
        # create parameters, so disabled ablations have no unused gates.
        self.gates = nn.ParameterDict()
        for name, active in (
            ("pharm_from_relation", self.options["pharmacophore_interaction"]),
            ("residue_from_relation", self.options["residue_interaction"]),
            ("residue_from_pharm", self.options["residue_pharmacophore"]),
            ("pharm_from_residue", self.options["residue_pharmacophore"]),
        ):
            if active:
                self.gates[name] = nn.Parameter(torch.tensor(logit, dtype=torch.float32))

    def _attend(self, queries, keys):
        # Normalize only the operands used for cosine similarity.
        scores = (F.normalize(queries, dim=-1) @ F.normalize(keys, dim=-1).T) / self.temperature
        weights = scores.softmax(dim=-1)
        return weights @ keys, weights

    def _update(self, tokens, context, name, *, normalize=True):
        # Preserve the original token identity; learn how much context to add.
        gate = self.gates[name].sigmoid()
        # A frozen attention pathway must also disable its own dropout.
        context = F.dropout(context, p=self.dropout.p,
                            training=self.training and self.gates[name].requires_grad)
        updated = tokens + gate * context
        return F.normalize(updated, dim=-1) if normalize else updated

    def relation_context(self, residues, pharmacophores, relations):
        """Read the global relation prototypes without modifying them."""
        weights = {}
        if self.options["pharmacophore_interaction"]:
            context, weights["pharm_to_interaction_attention"] = self._attend(
                pharmacophores, relations
            )
            pharmacophores = self._update(pharmacophores, context, "pharm_from_relation")
        if self.options["residue_interaction"]:
            context, weights["residue_to_interaction_attention"] = self._attend(
                residues, relations
            )
            residues = self._update(residues, context, "residue_from_relation")
        return residues, pharmacophores, weights

    def exchange_context(self, residues, pharmacophores):
        """Bidirectional attention from the same pre-update representations."""
        weights = {}
        residue_context = None
        if self.options["residue_pharmacophore"]:
            scores = (F.normalize(residues, dim=-1)
                      @ F.normalize(pharmacophores, dim=-1).T) / self.temperature
            r_to_p = scores.softmax(dim=-1)
            p_to_r = scores.T.softmax(dim=-1)
            residue_context = r_to_p @ pharmacophores
            pharm_context = p_to_r @ residues
            if self.options.get("bounded_context", False):
                residue_context = cap_context_scale(residue_context, residues)
                pharm_context = cap_context_scale(pharm_context, pharmacophores)
            residues = self._update(residues, residue_context, "residue_from_pharm", normalize=False)
            pharmacophores = self._update(pharmacophores, pharm_context, "pharm_from_residue", normalize=False)
            weights.update(residue_to_pharm_attention=r_to_p,
                           pharm_to_residue_attention=p_to_r)
        return residues, pharmacophores, residue_context, weights



class GeometryNodeFusion(nn.Module):
    """Fuse identity and geometric context with a trainable residual MLP."""

    def __init__(self, token_dim, context_dim, dropout):
        super().__init__()
        self.context_encoder = nn.Sequential(
            nn.Linear(token_dim + context_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, token_dim),
        )

    def forward(self, identity, context):
        # Geometry is fused before constructing unit relational tokens.
        update = self.context_encoder(torch.cat((identity, context), dim=-1))
        return F.normalize(identity + update, dim=-1)


def pool_geometry(pair_hidden, distance_probs, near_bins, attention_logits=None):
    """Aggregate predicted pair context in both directions.

    Normalize relative proximity for pooling, but multiply by its absolute
    maximum so uniformly distant candidates do not create strong messages.
    Include the full distogram and retain maximum proximity separately.
    """
    proximity = distance_probs[..., :near_bins].sum(dim=-1)  # [R,P]
    pair_features = torch.cat((pair_hidden, distance_probs), dim=-1)

    # A learned compatibility correction, bounded to preserve the proximity prior.
    weights = proximity if attention_logits is None else proximity * attention_logits.tanh().exp()
    residue_weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    pharm_weights = weights / weights.sum(dim=0, keepdim=True).clamp_min(1e-8)
    top_pharms = proximity.topk(min(3, proximity.size(1)), dim=1).values
    top_residues = proximity.topk(min(3, proximity.size(0)), dim=0).values

    residue_strength = top_pharms.mean(dim=1, keepdim=True)  # [R, 1]
    pharm_strength = top_residues.mean(dim=0).unsqueeze(-1)  # [P, 1]

    residue_context = torch.einsum("rp,rph->rh", residue_weights, pair_features)
    pharm_context = torch.einsum("rp,rph->ph", pharm_weights, pair_features)
    residue_context = torch.cat((residue_context * residue_strength, residue_strength), dim=-1)
    pharm_context = torch.cat((pharm_context * pharm_strength, pharm_strength), dim=-1)
    return residue_context, pharm_context




class GeometryFirstInteractionModel(nn.Module):
    """Predict geometry, update BOTH nodes, then perform relational reasoning.

    The final shared node embeddings now explicitly contain predicted
    geometry; ground-truth intermolecular distances remain loss targets only.
    """

    def __init__(
        self, *, protein_dim, num_pharm_types, site_bins, pharm_bins,
        interaction_types=INTERACTION_TYPES, token_dim=128, hidden_dim=64,
        site_hidden_dim=64, pair_dropout=0.2, site_dropout=0.15,
        cross_attention=None, trigonometry=None,
        alignment_mode="shared", alignment_dim=None, representation=None, pharm_type_names=None,
    ):
        super().__init__()
        representation = representation or {}
        self.token_dim = token_dim
        self.alignment_mode = "shared"
        self.interaction_types = tuple(interaction_types)
        self.protein_adapter = ProteinAdapter(protein_dim, token_dim)
        self.ligand_adapter = LigandAdapter(num_pharm_types=num_pharm_types, d=token_dim)
        site_hidden_dim = site_hidden_dim or hidden_dim
        site_classes, pharm_classes = len(site_bins) - 1, len(pharm_bins) - 1
        self.site_near_bins = site_bins.index(8)
        self.pharm_near_bins = pharm_bins.index(8)
        self.alignment_head = SharedInteractionSpace(
            token_dim, hidden_dim, pharm_classes, self.interaction_types, pair_dropout,
            rich_edges=representation.get("rich_edges", False),
        )
        attention = dict(enabled=False, pharmacophore_interaction=True,
                         residue_interaction=True, residue_pharmacophore=True,
                         temperature=0.2, dropout=0.1, initial_gate=0.2)
        attention.update(cross_attention or {})
        self.cross_attention = SharedCrossAttention(attention) if attention["enabled"] else None

        # Levels 1 and 2: geometric encoders and distributions.
        self.site_head = nn.Sequential(
            nn.Linear(2 * token_dim, site_hidden_dim), nn.GELU(), nn.Dropout(site_dropout)
        )
        self.site_distogram = nn.Linear(site_hidden_dim, site_classes)
        self.residue_projection = nn.Linear(token_dim + site_hidden_dim + site_classes, hidden_dim)
        self.pharm_projection = nn.Linear(token_dim, hidden_dim, bias=False)
        self.pair_product = nn.Linear(hidden_dim, hidden_dim, bias=False) if representation.get("pair_product") else None
        rich_pair = representation.get("rich_pair", False)
        self.pair_residue = nn.Linear(hidden_dim, hidden_dim) if rich_pair else None
        self.pair_pharm = nn.Linear(hidden_dim, hidden_dim, bias=False) if rich_pair else None
        if rich_pair and self.pair_product is None:
            self.pair_product = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.pair_encoder = nn.Sequential(
            nn.GELU(), nn.Dropout(pair_dropout), nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(), nn.Dropout(pair_dropout),
        )
        self.trigonometry = (TrigonometryRefinement(hidden_dim, trigonometry)
                            if (trigonometry or {}).get("enabled") else None)
        self.pharm_distogram = nn.Linear(hidden_dim, pharm_classes)

        # Orientation property
        orientation = representation.get("orientation_heads", False)
        if orientation and (pharm_type_names is None or self.trigonometry is None):
            raise ValueError("Orientation heads require pharmacophore vocabulary and trigonometry")

        bins = representation.get("orientation_bins", 0)
        if type(bins) is not int or (bins != 0 and (bins < 8 or bins % 2 or not orientation)):
            raise ValueError(
                "orientation_bins must be 0 or an even integer >= 8 "
                "with orientation_heads enabled"
            )

        self.register_buffer("orientation_centers", spherical_bins(bins) if bins else None)
        self.approach_head = nn.Linear(hidden_dim, bins or 3) if orientation else None
        self.direction_head = nn.Linear(hidden_dim, bins or 3) if orientation else None
        self.orientation_fusion = nn.Linear(12, hidden_dim, bias=False) if orientation else None

        # Final nodes: preserve identity while integrating pair geometry.
        pooled_dim = hidden_dim + pharm_classes + 1
        self.residue_fusion = GeometryNodeFusion(
            token_dim, site_hidden_dim + site_classes + pooled_dim, pair_dropout
        )
        self.pharm_fusion = GeometryNodeFusion(token_dim, pooled_dim, pair_dropout)
        self.geometry_attention = nn.Linear(hidden_dim, 1) if representation.get("geometry_attention") else None
        geometry_dim = representation.get("latent_geometry_dim", 0)
        self.latent_residue = nn.Linear(token_dim, geometry_dim) if geometry_dim else None
        self.latent_pharm = nn.Linear(token_dim, geometry_dim) if geometry_dim else None
        self.latent_geometry_bias = nn.Parameter(torch.zeros(())) if geometry_dim else None

        # Use the exact feature vocabulary used by the label mapper.
        self.register_buffer("directional_pharm_types", None, persistent=False)
        self.register_buffer("axial_pharm_types", None, persistent=False)
        if pharm_type_names is not None:
            self.directional_pharm_types = torch.tensor(
                [str(name).casefold() in ("aromatic", "donor", "halogen") for name in pharm_type_names],
                dtype=torch.bool,
            )
            self.axial_pharm_types = torch.tensor(
                [str(name).casefold() == "aromatic" for name in pharm_type_names],
                dtype=torch.bool,
            )
        self.register_buffer("relation_compatibility", None, persistent=False)
        if representation.get("compatible_retrieval"):
            self.relation_compatibility = torch.tensor([
                [str(name).casefold() in {f.casefold() for f in FEATURE_FOR_INTERACTION[k]} for k in self.interaction_types]
                for name in pharm_type_names
            ], dtype=torch.bool)

    def geometry_modules(self):
        """Only modules upstream of the two geometric distance heads."""
        return (
            self.protein_adapter, self.ligand_adapter,
            self.alignment_head.residue_projection,
            self.alignment_head.pharmacophore_projection,
            self.site_head, self.site_distogram,
            self.residue_projection, self.pharm_projection,
            self.pair_residue, self.pair_pharm, self.pair_product,
            self.pair_encoder, self.trigonometry, self.pharm_distogram,
            self.approach_head, self.direction_head, self.orientation_fusion,
        )

    def geometry_parameter_ids(self):
        ids = {
            id(parameter)
            for module in self.geometry_modules() if module is not None
            for parameter in module.parameters()
        }
        if self.cross_attention is not None:
            ids.update(id(p) for name, p in self.cross_attention.gates.items()
                       if name in ("residue_from_pharm", "pharm_from_residue"))
        return ids

    def set_stage(self, stage, freeze_adapters=True):
        self.stage = stage
        self.freeze_adapters = freeze_adapters
        self.geometry_frozen = stage == "chemistry"

        geometry_ids = self.geometry_parameter_ids()

        early_ids = {
            id(p)
            for module in self.geometry_modules()[:4]
            for p in module.parameters()
        }

        for p in self.parameters():
            if stage == "geometry":
                active = id(p) in geometry_ids

            elif stage == "chemistry":
                active = id(p) not in geometry_ids

            else:
                active = (
                    not freeze_adapters
                    or id(p) not in early_ids
                )

            p.requires_grad_(active)
            p.grad = None

        self.train(self.training)


    def train(self, mode=True):
        super().train(mode)

        if getattr(self, "stage", None) == "chemistry":
            frozen = self.geometry_modules()

        elif (
            getattr(self, "stage", None) == "joint"
            and getattr(self, "freeze_adapters", False)
        ):
            frozen = self.geometry_modules()[:4]

        else:
            frozen = ()

        for module in frozen:
            if module is not None:
                module.eval()

        return self

    def predict_geometry(self, residues, pharmacophores, ligand_context,
                         protein_ca_positions, pharm_positions, pharm_directions=None, axial=None,
                         protein_frames=None, protein_frame_valid=None, directional=None):
        """Levels 1 and 2: geometric supervision before chemical attention."""
        if ligand_context is None:
            ligand_context = pharmacophores.mean(0, keepdim=True).expand_as(residues)
        # Level 1;

        # MLP residues + context -> [R, hidden_dim]
        site_hidden = self.site_head(torch.cat((residues, ligand_context), -1))
        # [R, hidden_dim] -> [R, number of classes in distributions (bins size)]
        site_logits = self.site_distogram(site_hidden)
        # Softmax -> [R, len(bins)]
        site_probs = site_logits.softmax(-1)

        # Level 2:
        # residues + site_hidden + site_probs -> [R, hidden_dim]
        residue_context = self.residue_projection(torch.cat(
            (residues, site_hidden, site_probs), dim=-1
        ))
        # [P, hidden_dim]
        pharm_context = self.pharm_projection(pharmacophores)
        r, p = residue_context[:, None], pharm_context[None, :]
        # [R, P, hidden_dim]
        pair_input = r + p
        if self.pair_residue is not None:
            pair_input = (self.pair_residue(residue_context)[:, None]
                          + self.pair_pharm(pharm_context)[None, :])
        if self.pair_product is not None:
            pair_input = pair_input + self.pair_product(r * p)
        pair_hidden = self.pair_encoder(pair_input)
        
        #TankBind geometry relationship between R and P
        # protein: [R,P, triangle_dim]
        # ligand:  [R,P, triangle_dim]
        # -> concat -> mlp -> [R, P, H]
        # + Orientation relationship between R and P:
        # # The downstream orientation heads predict two angular distributions
        # in each residue's local backbone frame, centered at Cα:
        #   Approach: where the pharmacophore center lies relative to Cα.
        #   Bound direction: which way the pharmacophore's own vector or axis points.
        # For axial features (e.g., aromatic ring normals), v and -v are equivalent.
        # For directional features, v and -v describe distinct orientations.
        if self.trigonometry is not None:
            # [R, P, H]
            pair_hidden = self.trigonometry(
                pair_hidden, 
                protein_ca_positions, 
                pharm_positions,
                pharm_directions=pharm_directions, 
                axial=axial,
                protein_frames=protein_frames, 
                protein_frame_valid=protein_frame_valid
            )
        orientation_output = {}
        if self.approach_head is not None:
             # Predict where the pharmacophore lies relative to Cα (approach)
            # and how its own vector or axis is oriented (bound direction).
            # Both predictions use the residue's local backbone frame.
            approach_logits = self.approach_head(pair_hidden)
            direction_logits = self.direction_head(pair_hidden)

            if self.orientation_centers is not None:
                # Distribution mode: each head returns [R, P, 48] logits in F2.
                # Build a differentiable context for fusion and decode [R, P, 3]
                # modal vectors for angular evaluation.
                context, approach, direction = orientation_context(
                    approach_logits,
                    direction_logits,
                    self.orientation_centers,
                    axial,
                    directional,
                )
                # Keep the full logits and bin centers for orientation supervision.
                orientation_output.update(
                    orientation_centers=self.orientation_centers,
                    pharm_approach_logits=approach_logits,
                    pharm_bound_direction_logits=direction_logits,
                )
            else:
                # Vector mode: normalize each [R, P, 3] prediction.
                approach = F.normalize(approach_logits, dim=-1)
                direction = F.normalize(direction_logits, dim=-1)
                
                 # An unsigned axis is unchanged by flipping its direction.
                # The six upper-triangular entries of vvᵀ preserve that symmetry.
                i, j = torch.triu_indices(3, 3, device=pair_hidden.device)
                axis_features = (direction[..., i] * direction[..., j]) * axial[None, :, None]
                # Keep the signed vector for directional, non-axial features.
                signed = direction * (~axial & directional)[None, :, None]
                # [R, P, 12] = 3 approach + 3 signed direction + 6 axial features.
                context = torch.cat((approach, signed, axis_features), dim=-1)

            orientation_output.update(
                pharm_approach_pred=approach,
                pharm_bound_direction_pred=direction,
            )
             # Project the orientation context to hidden_dim and add it only
            # for residues with a valid backbone frame. Shape stays [R, P, H].
            frame_mask = torch.as_tensor(
                protein_frame_valid, device=pair_hidden.device, dtype=torch.bool
            )
            pair_hidden = pair_hidden + self.orientation_fusion(context) * frame_mask[:, None, None]
        
        # Predict a distance distribution for each residue–pharmacophore pair.
        # In F2, both tensors have shape [R, P, 8]. Softmax runs over distance bins.
        pair_logits = self.pharm_distogram(pair_hidden)
        pair_probs = pair_logits.softmax(-1)
        return site_hidden, site_logits, site_probs, pair_hidden, pair_logits, pair_probs, orientation_output

    def forward(self, protein_embeddings, ligand_features, *,
                protein_ca_positions=None, protein_frames=None, protein_frame_valid=None, return_embeddings=False):
        protein = self.protein_adapter(protein_embeddings)["tokens"]
        ligand = self.ligand_adapter(**ligand_features)["tokens"]
        residues, pharmacophores = self.alignment_head.encode_nodes(protein, ligand)

        # Only residue/pharmacophore exchange before geometry: no relation
        # prototype information is used by either geometric prediction head.
        ligand_context, attention_weights = None, {}
        if self.cross_attention is not None:
            # Residues = Residues emb +  ligand_context
            # Pharmacophores = Ligand emb + residue_context (not returned)
            # Attention_weights = Softmax(R * P.T/ Temperature)
            residues, pharmacophores, ligand_context, attention_weights = (
                self.cross_attention.exchange_context(residues, pharmacophores)
            )
        # Save the tensors before adding geometrical meanings
        pre_residues, pre_pharms = residues, pharmacophores

        axial, directional = None, None
        # for axial pharm types, they do not have directions
        # rather they behave as a plane and requires special approach
        if self.axial_pharm_types is not None:
            # Separating axial and directional pharm types
            types = torch.as_tensor(ligand_features["pharm_types"], device=residues.device, dtype=torch.long)
            axial = self.axial_pharm_types[types]
            directional = self.directional_pharm_types[types]

        # Site_hidden: [R, hidden]: MLP of (residue + ligand context)
        # site_logits: [R, len(bins of distance distribution) ]
        # site_probs: softmax of site logits, what is the distribution of distance between the 
        # closest ligand atom to residue i
        # pair_hidden: [R, P, H]: r + p -> TankBind trigonometry -> [R, P, H]
        # -> add orientation context
        # distance_logits: [R, P, len(bins)]: mlp of pair hidden to number of classes
        # in histogram of distance from R -> P 
        # distance_probs: softmax of distance logits
        # orientation_output: dictionary of information achived during orientation module
        site_hidden, site_logits, site_probs, pair_hidden, distance_logits, distance_probs, orientation_output = (
            self.predict_geometry(
                residues, 
                pharmacophores, 
                ligand_context,
                protein_ca_positions, 
                ligand_features["pharm_positions"],
                ligand_features.get("pharm_directions"), 
                axial,
                protein_frames, 
                protein_frame_valid, 
                directional
            )
        )

        # Explicitly update DATA ENTITY nodes with the learned geometry.
        # Pool pair features and predicted distance distributions into one
        # context vector per residue and one per pharmacophore. Predicted
        # proximity weights the pooling, with an optional learned correction.
        # residue_context: [R, P, pair features + classes of distance probabilities + 1 scalar 
        # summarizes probability to the candidates]
        # pharm_context: [R, P, similar to above]
        residue_context, pharm_context = pool_geometry(
            pair_hidden, distance_probs, self.pharm_near_bins,
            self.geometry_attention(pair_hidden).squeeze(-1) if self.geometry_attention is not None else None,
        )
        # [R, H]: mlp after concating information
        residues = self.residue_fusion(residues, torch.cat(
            (site_hidden, site_probs, residue_context), dim=-1
        ))
        # [P, H]
        pharmacophores = self.pharm_fusion(pharmacophores, pharm_context)
        geometry_residues, geometry_pharms = residues, pharmacophores

        # Level 3: chemical relation attention acts only AFTER geometric fusion.
        # [7, H]: 7 types of relationships
        relations = F.normalize(self.alignment_head.relation_embeddings, dim=-1)
        # Cross attention between pharmacophores, residues and relations embedding
        if self.cross_attention is not None:
            residues, pharmacophores, relation_weights = self.cross_attention.relation_context(
                residues, pharmacophores, relations
            )
            attention_weights.update(relation_weights)

        # Pair-specific multiplicative features complement the endpoint sum.
        # Build a pair-specific correction from refined pair features, predicted
        # distance probabilities, and the two endpoint embeddings.
        # [R, P, D]
        edge_context = F.normalize(self.alignment_head.encode_edges(
            pair_hidden, # [R, P, H]
            distance_probs, # [R, P, len(bins)]
            residues, # [R, D]
            pharmacophores # [P, D]
        ), dim=-1)
        # [R, P , D]
        edges = F.normalize(residues[:, None] + pharmacophores[None, :] + edge_context, dim=-1)
        
        # Score each edge against all K relation prototypes. The learned scale
        # and per-relation bias turn cosine similarities into typed logits.
        typed_logits = self.alignment_head.logit_scale * (edges @ relations.T)
        typed_logits = typed_logits + self.alignment_head.relation_bias

        # Collapse the relation axis to get one residue ranking score per pharmacophore.
        # [R, P]
        retrieval_logits = typed_logits.amax(-1)
        if self.relation_compatibility is not None:
            types = torch.as_tensor(ligand_features["pharm_types"], device=typed_logits.device, dtype=torch.long)
            compatible = self.relation_compatibility[types]
            retrieval_logits = typed_logits.masked_fill(~compatible[None], -torch.inf).amax(-1)
            # Unsupported features have no modeled relation; use a finite constant.
            retrieval_logits = torch.where(compatible.any(-1)[None], retrieval_logits, -20.0)
        
        # Sum the site distogram bins below the near-distance boundary (8 Å in F2).
        # Convert that probability to a binary site logit.
        site_near = site_probs[:, :self.site_near_bins].sum(-1)  # [R]
        output = dict(
            pair_logits=typed_logits,                                          # [R, P, K]
            pharm_site_logits=retrieval_logits,                                # [R, P]
            site_logits=torch.logit(site_near.clamp(1e-6, 1 - 1e-6)),           # [R]
            site_distance_logits=site_logits,                                  # [R, 5]
            pharm_distance_logits=distance_logits,                             # [R, P, 8]
            site_distance_probs=site_probs,                                    # [R, 5]
            pharm_distance_probs=distance_probs,                               # [R, P, 8]
            shared_alignment_scores=residues @ pharmacophores.T,               # [R, P]
        )
        # Include orientation predictions and, in distribution mode, their logits.
        output.update(orientation_output)
        if self.relation_compatibility is not None:
            output["compatible_relations"] = compatible  # [P, K]

        # Optional latent proximity head. Score pairs in a separate projected space.
        # This head is disabled when latent_geometry_dim is 0, as in F2.
        if self.latent_residue is not None:
            output["latent_geometry_logits"] = (
                10.0 * (
                    F.normalize(self.latent_residue(residues), dim=-1)
                    @ F.normalize(self.latent_pharm(pharmacophores), dim=-1).T
                )
                + self.latent_geometry_bias
            )  # [R, P]

        # Return intermediate and final embeddings for diagnostics or visualization.
        if return_embeddings:
            output.update(
                protein_tokens=protein,                               # [R, D]
                ligand_tokens=ligand,                                  # [P, D]
                site_embeddings=site_hidden,                          # [R, 64]
                pre_geometry_residue_tokens=pre_residues,              # [R, D]
                pre_geometry_pharmacophore_tokens=pre_pharms,          # [P, D]
                geometry_residue_tokens=geometry_residues,             # [R, D]
                geometry_pharmacophore_tokens=geometry_pharms,         # [P, D]
                world_residue_tokens=residues,                         # [R, D]
                world_pharmacophore_tokens=pharmacophores,             # [P, D]
                world_edge_tokens=edges,                               # [R, P, D]
                world_relation_tokens=relations,                       # [K, D]
            )
            output.update(attention_weights)
        return output


    @staticmethod
    def hierarchical_scores(output):
        return {"site": output["site_logits"].sigmoid(),
                "pharm_site": output["pharm_site_logits"].sigmoid(),
                "pair": output["pair_logits"].sigmoid()}
