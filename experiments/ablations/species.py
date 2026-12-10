"""The labelled validation and test species of the ablation studies."""

from typing import NamedTuple


class Species(NamedTuple):
    """A recorded dataset, its split and its digestion regime."""

    name: str
    split: str
    regime: str


SPECIES = (
    Species("Monodelphis_domestica", "validation", "nontryptic"),
    Species("Phaeodactylum_tricornutum", "test", "tryptic"),
    Species("Chromera_Velia", "test", "nontryptic"),
    Species("Oryzias_latipes", "test", "nontryptic"),
    Species("N_crassa", "test", "phospho"),
)
