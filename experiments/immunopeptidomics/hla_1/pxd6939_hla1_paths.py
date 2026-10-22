"""Configured reference and binding annotation paths for HLA-I figures."""

from experiments.immunopeptidomics.shared.deleak import BENCHMARKS

_BENCHMARK = BENCHMARKS["hla1_pxd6939"]
GT_PARQUET = _BENCHMARK.gt
GT_ALLELE_BINDERS = _BENCHMARK.binding_annotations
