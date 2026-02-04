# The Dipeptide Bug: Root Cause Analysis

## Summary

AlphaNovo was producing 2-character dipeptide predictions (e.g., "KI", "KK") instead of full-length peptide sequences. This document explains why the bug occurred and how it was fixed.

## The Data Flow

```
HDF File (de novo mode)
    │
    │  sequence = "" (empty - no ground truth)
    ▼
Tokenizer (converters.py:55)
    │
    │  "" → [CLS, EOS] = [2, 4] (2 tokens)
    ▼
Inference (inference.py)
    │
    │  target_length = gt_tokens.size(1) = 2
    │  predictions truncated to 2 tokens
    ▼
Output
    │
    │  "KI", "KK", etc. (dipeptides)
```

## Why It Happened

### Step 1: Empty Sequences in De Novo Mode

In de novo peptide sequencing, we don't have ground truth sequences. The HDF files contain:

```python
# In the HDF file
sequence = ""  # Empty string - no ground truth available
```

### Step 2: Tokenization of Empty Sequences

The tokenizer in `alphanovo/data/converters.py` (line 55) converts sequences to token IDs:

```python
def tokenize_sequence(sequence: str, alphabet: Alphabet) -> List[int]:
    """Convert sequence to token IDs."""
    tokens = [alphabet.cls_idx]  # Start with CLS token

    for char in sequence:  # Empty string → no iterations
        tokens.append(alphabet.token_to_idx[char])

    tokens.append(alphabet.eos_idx)  # End with EOS token
    return tokens
```

For an empty sequence:
- `sequence = ""`
- Loop runs 0 times (no amino acids)
- Result: `[CLS, EOS]` = `[2, 4]` (only 2 tokens)

### Step 3: The Bug in Inference Code

In `alphanovo/model/mixins/inference.py`, the prediction step used:

```python
# BUGGY CODE
target_length = gt_tokens.size(1)  # = 2 for empty sequences!

# Later in the code...
predictions = predictions[:, :target_length]  # Truncate to 2 tokens!
```

The code assumed `gt_tokens` always contained real sequence information. It used the ground truth length to truncate predictions, which is useful during training (to match prediction length to target length for loss computation).

**But in de novo mode:**
- `gt_tokens = [CLS, EOS]` (length 2)
- `target_length = 2`
- ALL predictions truncated to 2 tokens
- Result: dipeptides like "KI", "KK"

## The Fix

The fix checks whether `gt_tokens` contains actual amino acid content before using it to truncate predictions:

```python
# FIXED CODE
target_length = None
if gt_tokens is not None:
    # Check if any token beyond CLS (position 0) and EOS is a real amino acid
    # A real sequence would have tokens other than CLS, EOS, and PAD
    has_real_content = (
        (gt_tokens[:, 1:-1] != self.alphabet.eos_idx)
        & (gt_tokens[:, 1:-1] != self.alphabet.padding_idx)
    ).any()

    if has_real_content:
        target_length = gt_tokens.size(1)

# Now target_length is None for de novo mode
# Predictions are NOT truncated
```

### How the Check Works

For a real sequence like "PEPTIDE":
```
gt_tokens = [CLS, P, E, P, T, I, D, E, EOS, PAD, PAD, ...]
gt_tokens[:, 1:-1] = [P, E, P, T, I, D, E, EOS, PAD, PAD, ...]
                      ↑ These are NOT EOS or PAD
has_real_content = True
→ Use target_length for truncation
```

For an empty sequence (de novo mode):
```
gt_tokens = [CLS, EOS]
gt_tokens[:, 1:-1] = []  (empty slice)
has_real_content = False
→ target_length = None
→ No truncation applied
```

## Verification

After the fix:

| Metric | Before Fix | After Fix |
|--------|------------|-----------|
| Sequence lengths | All 2 chars | 5-100 chars |
| Mean length | 2.0 AA | 13.7 AA |
| FASTA match rate | 0% | 5.5% |
| Sequences ≥ 6 AA | 0% | 99.99% |

## Lessons Learned

1. **Always validate assumptions about input data**: The code assumed `gt_tokens` would always have meaningful content.

2. **Test with de novo data**: The bug only manifested in de novo mode where ground truth is unavailable.

3. **Check edge cases**: Empty sequences are a valid edge case that should be handled explicitly.

4. **Add defensive checks**: When using input data to control output behavior (like truncation), verify the input is valid first.
