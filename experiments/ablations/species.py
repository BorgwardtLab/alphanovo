"""Define the ordered validation and test species used in ablation studies."""

from typing import NamedTuple


class Species(NamedTuple):
    """Identify a cohort, its display name, split and digestion regime.

    Parameters
    ----------
    name : str
        Recorded dataset identity.
    display_name : str
        Scientific species name for figure headings.
    split : str
        Validation or test split.
    regime : str
        Recorded digestion regime.
    """

    name: str
    display_name: str
    split: str
    regime: str

    @property
    def cohort(self) -> str:
        """Return the displayed cohort identifier used in analysis rows."""
        return f"{self.split.title()}: {self.name.replace('_', ' ')}"


SPECIES = (
    Species("Monodelphis_domestica", r"$\mathit{M.\ domestica}$", "validation", "nontryptic"),
    Species("Phaeodactylum_tricornutum", r"$\mathit{P.\ tricornutum}$", "test", "tryptic"),
    Species("Chromera_Velia", r"$\mathit{C.\ velia}$", "test", "nontryptic"),
    Species("Oryzias_latipes", r"$\mathit{O.\ latipes}$", "test", "nontryptic"),
    Species("N_crassa", r"$\mathit{N.\ crassa}$", "test", "phospho"),
)

TEST_REGIMES = {species.name: species.regime for species in SPECIES if species.split == "test"}
NONTRYPTIC = tuple(name for name, regime in TEST_REGIMES.items() if regime == "nontryptic")
SPECIES_COHORTS = tuple((species.cohort, species.display_name) for species in SPECIES)
