"""Generate a test FASTA file with known HLA-I 9-mer epitopes and random peptides.

Produces a mix of well-characterized viral epitopes (known binders for specific
HLA alleles) and random 9-mers, plus some non-9-mer decoys to exercise the
filtering step.
"""

import random
from pathlib import Path

import typer
from loguru import logger

app = typer.Typer()

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

KNOWN_EPITOPES: list[str] = [
    # HLA-A*02:01 binders
    "GILGFVFTL",  # Influenza M1
    "GLCTLVAML",  # EBV BMLF1
    "NLVPMVATV",  # CMV pp65
    "FLPSDFFPS",  # HBV core
    "ILKEPVHGV",  # HIV RT
    "SLYNTVATL",  # HIV Gag
    "KLVALGINAV",  # doesn't count - 10mer, will be filtered
    "LLFGYPVYV",  # HTLV Tax
    "SLLMWITQC",  # NY-ESO-1
    "YLQLVFGIE",  # Tyrosinase
    "KTWGQYWQV",  # gp100
    "IMDQVPFSV",  # gp100
    "YMDGTMSQV",  # Tyrosinase
    "AAGIGILTV",  # MART-1
    "CLLWSFQTS",  # Telomerase
    "LLDFVRFMGV",  # 10mer decoy
    "FLLSLGIHL",  # HCV NS5B
    "KLSYGIATV",  # Flu NA
    "FLYALALLL",  # EBV LMP2
    "CLGGLLTMV",  # EBV LMP2
    # HLA-A*01:01 binders
    "VSDGGPNLY",  # Influenza PB1
    "CTELKLSDY",  # Influenza PA
    "LTDEMIAQY",  # SARS-CoV-2 ORF1ab
    "TTDPSFLGRY",  # 10mer decoy
    "YLDAYNLTY",  # MAGE-A1
    "EVDPIGHLY",  # MAGE-A3
    "RSDSGQQARY",  # 10mer decoy
    "ATDALMTGY",  # CMV UL83
    "YSEHPTFTSQY",  # 11mer decoy
    # HLA-A*03:01 binders
    "RLRAEAQVK",  # Influenza NP
    "ILRGSVAHK",  # Influenza NP
    "RIRGGDIFK",  # HIV Nef
    "KIRLRPGGK",  # HIV Gag
    "QVPLRPMTYK",  # 10mer decoy
    "RLLDRLVRY",  # Tyrosinase
    "SLFRAVITK",  # SARS-CoV-2
    "KTFPPTEPK",  # SARS-CoV-2
    # HLA-A*24:02 binders
    "AYGLDFYIL",  # Survivin
    "RYPLTFGWCF",  # 10mer decoy
    "RYLKDQQLL",  # WT1
    "DYGIPIIEL",  # MUC1
    "EYLVSFGVW",  # HIV Env
    "TYGPVFMCL",  # Flu NP
    "RFYKTLRAEQASQEV",  # 15mer decoy
    # HLA-B*07:02 binders
    "TPRVTGGGAM",  # 10mer decoy
    "RPHERNGFTVL",  # 11mer decoy
    "SPSVDKARAEL",  # 11mer decoy
    "RPHERWWEL",  # custom 9mer for B7
    "APRGPHGGAAS",  # 11mer decoy
    "IPSINVHHY",  # CMV pp65
    "GPGHKARVL",  # HIV Gag
    "FPTKDVALR",  # Flu PB1
    "SPRWYFYYL",  # SARS-CoV-2 Orf1ab
    # HLA-B*08:01 binders
    "FLRGRAYGL",  # EBV EBNA3A
    "RAKFKQLL",  # 8mer decoy
    "ELKRKMIYM",  # EBV BZLF1
    "QAKWRLQTL",  # EBV EBNA3A
    # HLA-B*44:02 binders
    "EENLLDFVRF",  # 10mer decoy
    "EEYLQAFTY",  # ICP47/HSV
    "EEKLIVVLF",  # EBNA3C
    "EEGIGILTV",  # dummy
    "EEFGQAFNV",  # dummy
]


def generate_random_9mer() -> str:
    """Generate a random 9-mer peptide sequence."""
    return "".join(random.choices(AMINO_ACIDS, k=9))  # noqa: S311


def generate_random_peptide(min_len: int = 7, max_len: int = 15) -> str:
    """Generate a random peptide of variable length."""
    length = random.randint(min_len, max_len)  # noqa: S311
    return "".join(random.choices(AMINO_ACIDS, k=length))  # noqa: S311


@app.command()
def main(
    output_path: Path = typer.Option(
        "experiments/logo/test_peptides.fasta",
        "--output",
        "-o",
        help="Output FASTA file path",
    ),
    n_random_9mers: int = typer.Option(200, "--n-random-9mers", help="Number of random 9-mers to add"),
    n_random_other: int = typer.Option(100, "--n-random-other", help="Number of random non-9-mer peptides"),
    seed: int = typer.Option(42, "--seed", "-s", help="Random seed for reproducibility"),
) -> None:
    """Generate a test FASTA file with known epitopes and random peptides."""
    random.seed(seed)

    peptides: list[tuple[str, str]] = []

    peptides = [(f"known_epitope_{i + 1}", epitope) for i, epitope in enumerate(KNOWN_EPITOPES)]
    peptides.extend((f"random_9mer_{i + 1}", generate_random_9mer()) for i in range(n_random_9mers))
    peptides.extend((f"random_other_{i + 1}", generate_random_peptide()) for i in range(n_random_other))

    random.shuffle(peptides)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for name, seq in peptides:
            f.write(f">{name}\n{seq}\n")

    n_9mers = sum(1 for _, seq in peptides if len(seq) == 9)
    logger.info(f"Wrote {len(peptides)} peptides ({n_9mers} are 9-mers) to {output_path}")


if __name__ == "__main__":
    app()
