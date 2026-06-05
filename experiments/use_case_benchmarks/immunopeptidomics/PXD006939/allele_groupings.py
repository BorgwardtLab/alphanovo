import json

import pandas as pd
from loguru import logger
from pyprojroot import here


# TODO: Split HLA-I/HLA-II grouping logic into helpers so C901 and PLR0912 suppressions can be removed.
def build_hla_homozygous_allele_groups() -> tuple[dict, dict]:  # noqa: C901, PLR0912
    with open(
        here() / "experiments/use_case_benchmarks/immunopeptidomics/PXD006939/hla_file_to_allele_mapping.json"
    ) as f:
        hla_file_to_allele_mapping = json.load(f)

    with open(here() / "experiments/use_case_benchmarks/immunopeptidomics/PXD006939/file_mappings_exist.json") as f:
        file_mappings_exist = json.load(f)

    hla_i_genes = ["A", "B", "C"]
    hla_ii_genes = ["DRB1", "DQB1"]

    hla_i_df = pd.DataFrame()
    hla_ii_df = pd.DataFrame()

    for file_name, file_data in hla_file_to_allele_mapping.items():
        hla_i_homozygous = []
        for gene in hla_i_genes:
            homozygous = all(allele == file_data["alleles"][gene][0] for allele in file_data["alleles"][gene])
            if homozygous:
                hla_i_homozygous.append(gene)
        hla_ii_homozygous = []

        for gene in hla_ii_genes:
            homozygous = all(allele == file_data["alleles"][gene][0] for allele in file_data["alleles"][gene])
            if homozygous:
                hla_ii_homozygous.append(gene)

        if len(hla_i_homozygous) == len(hla_i_genes):
            file_df = pd.DataFrame(file_data["alleles"])[hla_i_genes].drop_duplicates()
            file_df["file_name"] = file_name
            hla_i_df = pd.concat([hla_i_df, file_df])

        if len(hla_ii_homozygous) == len(hla_ii_genes):
            file_df = pd.DataFrame(file_data["alleles"])[hla_ii_genes].drop_duplicates()
            file_df["file_name"] = file_name
            hla_ii_df = pd.concat([hla_ii_df, file_df])

    hla_i_genes.append("index")
    hla_ii_genes.append("index")

    hla_i_df = hla_i_df.reset_index(drop=True).reset_index().set_index(hla_i_genes)
    hla_ii_df = hla_ii_df.reset_index(drop=True).reset_index().set_index(hla_ii_genes)

    hla_i_gene_columns = [gene for gene in hla_i_genes if gene != "index"]
    hla_ii_gene_columns = [gene for gene in hla_ii_genes if gene != "index"]

    hla_i_df_reset = hla_i_df.reset_index()
    hla_ii_df_reset = hla_ii_df.reset_index()

    grouped_i = hla_i_df_reset.groupby(hla_i_gene_columns)["file_name"].apply(list).to_dict()
    grouped_ii = hla_ii_df_reset.groupby(hla_ii_gene_columns)["file_name"].apply(list).to_dict()

    for hla_i_homozygous_allele_group, files in grouped_i.items():
        for file in files:
            if file not in file_mappings_exist["HLA-I"]:
                logger.warning(f"File {file} not found in file_mappings_exist")
                files.remove(file)
        grouped_i[hla_i_homozygous_allele_group] = files

    for hla_ii_homozygous_allele_group, files in grouped_ii.items():
        for file in files:
            if file not in file_mappings_exist["HLA-II"]:
                logger.warning(f"File {file} not found in file_mappings_exist")
                files.remove(file)
        grouped_ii[hla_ii_homozygous_allele_group] = files

    return grouped_i, grouped_ii


def main() -> None:
    grouped_i, grouped_ii = build_hla_homozygous_allele_groups()

    for hla_i_homozygous_allele_group, files in grouped_i.items():
        logger.info(f"HLA-I Homozygous Allele Group: {hla_i_homozygous_allele_group}")
        logger.info(f"Files: {files}")

    for hla_ii_homozygous_allele_group, files in grouped_ii.items():
        logger.info(f"HLA-II Homozygous Allele Group: {hla_ii_homozygous_allele_group}")
        logger.info(f"Files: {files}")


if __name__ == "__main__":
    main()
