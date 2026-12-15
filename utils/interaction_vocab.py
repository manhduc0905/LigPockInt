"""One authoritative channel order shared by labels, models and metrics."""

LEGACY_INTERACTION_TYPES = ("HBOND", "HYDROPHOBIC", "SALT_BRIDGE", "PI_STACK")
INTERACTION_TYPES = LEGACY_INTERACTION_TYPES + (
    "PI_CATION", "HALOGEN_BOND", "WATER_BRIDGE",
)
FEATURE_FOR_INTERACTION = {
    "HBOND": frozenset(("Acceptor", "Donor")),
    "HYDROPHOBIC": frozenset(("Hydrophobe",)),
    "SALT_BRIDGE": frozenset(("Anion", "Cation")),
    "PI_STACK": frozenset(("Aromatic",)),
    "PI_CATION": frozenset(("Aromatic", "Cation")),
    "HALOGEN_BOND": frozenset(("Halogen",)),
    "WATER_BRIDGE": frozenset(("Acceptor", "Donor")),
}


def validate_interaction_types(types):
    """Four-channel legacy checkpoints and ordered seven-channel subsets."""
    types = tuple(types)
    if not types or types != tuple(t for t in INTERACTION_TYPES if t in types):
        raise ValueError(f"Invalid interaction channel order: {types}")
    return types
