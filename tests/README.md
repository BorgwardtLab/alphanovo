# Test suite notes.

To run the full test suite on multiple GPUs, run `sbatch ./tests/test.sh`

Select cluster resources with `make test-cluster SITE=hyde|dais|raven|viper`.
Viper selects two MI300A APUs and requires a ROCm environment.
Override SLURM parameters with `SBATCH_ARGS="..."`.
