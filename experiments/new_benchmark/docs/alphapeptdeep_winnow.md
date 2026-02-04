# AlphaPeptDeep Integration with Winnow

This document explains how to use AlphaPeptDeep in the Winnow calibration pipeline.

## Background

### Winnow Calibration

[Winnow](https://github.com/instadeepai/winnow) is a probability calibration framework for de novo peptide sequencing. It uses multiple features to recalibrate confidence scores:

1. **MS2 spectrum matching**: Compare predicted MS2 spectra to experimental spectra
2. **Retention time prediction**: Use iRT predictions to validate peptide assignments
3. **Mass error**: Difference between observed and theoretical precursor mass
4. **Beam search features**: Margin, entropy, and z-score from beam search results
5. **Chimeric features**: Runner-up sequence scoring

### AlphaPeptDeep

AlphaPeptDeep provides local MS2 spectrum prediction using deep learning models.

| Feature | AlphaPeptDeep |
|---------|---------------|
| API | Local Python |
| GPU | Local GPU |
| Installation | `pip install peptdeep` |
| Latency | Low (local) |
| Customization | Full access |

## Installation

AlphaPeptDeep is included in the benchmark dependencies:

```bash
cd experiments/new_benchmark
uv sync
```

Or install manually:

```bash
pip install peptdeep>=1.2.0
```

## Usage

### Standalone Script

Run Winnow-style calibration with AlphaPeptDeep:

```bash
# For AlphaNovo predictions
uv run python 03_winnow_scoring/run_winnow_alphapeptdeep.py \
    --predictions /path/to/alphanovo_predictions.csv \
    --output /path/to/calibrated_output.csv \
    --method alphanovo \
    --mz-tolerance 0.02 \
    --nce 30.0 \
    --batch-size 500

# For InstaNovo predictions
uv run python 03_winnow_scoring/run_winnow_alphapeptdeep.py \
    --predictions /path/to/instanovo_predictions.csv \
    --output /path/to/calibrated_output.csv \
    --method instanovo
```

### As a Winnow Feature

Use `AlphaPeptDeepFeatures` in the calibration pipeline:

```python
from winnow.calibration.calibrator import ProbabilityCalibrator
from winnow.calibration.calibration_features import (
    MassErrorFeature,
    BeamFeatures,
)
from winnow.constants import RESIDUE_MASSES

# Import AlphaPeptDeep features
from utils.alphapeptdeep_features import (
    AlphaPeptDeepFeatures,
    AlphaPeptDeepChimericFeatures,
)

# Create calibrator
calibrator = ProbabilityCalibrator()

# Add AlphaPeptDeep features
calibrator.add_feature(AlphaPeptDeepFeatures(mz_tolerance=0.02, nce=30.0))
calibrator.add_feature(AlphaPeptDeepChimericFeatures(mz_tolerance=0.02))

# Add other features
calibrator.add_feature(MassErrorFeature(residue_masses=RESIDUE_MASSES))
calibrator.add_feature(BeamFeatures())

# Fit and predict as usual
calibrator.fit(train_dataset)
calibrator.predict(test_dataset)
```

## API Reference

### AlphaPeptDeepFeatures

```python
class AlphaPeptDeepFeatures:
    """AlphaPeptDeep-based features for Winnow calibration.

    Parameters
    ----------
    mz_tolerance : float
        Mass tolerance in Da for matching predicted to experimental peaks.
    nce : float, optional
        Normalized collision energy for predictions, by default 30.0.
    batch_size : int, optional
        Batch size for predictions, by default 500.
    """

    @property
    def columns(self) -> List[str]:
        """Returns ["ion_matches", "ion_match_intensity"]."""

    def compute(self, dataset: CalibrationDataset) -> None:
        """Compute AlphaPeptDeep features for the dataset."""
```

### AlphaPeptDeepChimericFeatures

```python
class AlphaPeptDeepChimericFeatures:
    """AlphaPeptDeep-based chimeric features.

    Uses AlphaPeptDeep to predict MS2 spectra for runner-up sequences
    from beam search.

    Parameters
    ----------
    mz_tolerance : float
        Mass tolerance in Da.
    nce : float, optional
        Normalized collision energy, by default 30.0.
    """

    @property
    def columns(self) -> List[str]:
        """Returns ["chimeric_ion_matches", "chimeric_ion_match_intensity"]."""
```

## Output Columns

The AlphaPeptDeep features add the following columns to the dataset:

| Column | Description |
|--------|-------------|
| `ion_matches` | Fraction of predicted ions matched in experimental spectrum |
| `ion_match_intensity` | Fraction of experimental intensity matched by predictions |
| `alphapeptdeep_mz` | List of predicted m/z values |
| `alphapeptdeep_intensity` | List of predicted intensities |

## Performance Notes

1. **GPU Memory**: AlphaPeptDeep loads models into GPU memory. Use `batch_size` to control memory usage.

2. **First Run**: The first prediction batch is slower due to model loading.

3. **Sequence Cleaning**: Sequences are automatically cleaned to remove non-standard amino acids.

4. **Minimum Length**: Sequences shorter than 6 amino acids are skipped.

## Troubleshooting

### CUDA Errors

If you see CUDA errors, try reducing batch size:

```python
AlphaPeptDeepFeatures(mz_tolerance=0.02, batch_size=100)
```

### Import Errors

Ensure AlphaPeptDeep is installed:

```bash
pip install peptdeep>=1.2.0
```

### Low Matching Scores

Low ion matching scores can indicate:
1. Incorrect NCE setting
2. Modified peptides (current implementation doesn't support PTMs)
3. Non-standard fragmentation patterns

## References

- [AlphaPeptDeep](https://github.com/MannLabs/alphapeptdeep)
- [Winnow](https://github.com/instadeepai/winnow)
