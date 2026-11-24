"""Tests for fragment-field vocabulary validation at the data boundary."""

import numpy as np
import pytest
import torch

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import BaseSpectraDataset
from alphanovo.dataset.fragments import validate_fragment_annotation_fields


class TestValidateFragmentAnnotationFields:
    def test_accepts_known_codes_and_matching_padding(self):
        types = torch.tensor([[98, 121, 255, -100]])
        charges = torch.tensor([[1, 2, 255, -100]])
        numbers = torch.tensor([[1, 2, 255, -100]])

        validate_fragment_annotation_fields(types, charges, numbers)

    @pytest.mark.parametrize(
        ("types", "charges"),
        [
            (torch.tensor([[98, 255]]), torch.tensor([[1, 1]])),
            (torch.tensor([[255, 98]]), torch.tensor([[1, 255]])),
        ],
    )
    def test_mismatched_annotation_masks_raise(self, types, charges):
        numbers = torch.tensor([[1, 1]])

        with pytest.raises(ValueError, match="annotation masks must match"):
            validate_fragment_annotation_fields(types, charges, numbers)

    def test_unknown_type_code_raises(self):
        types = torch.tensor([[98, 42]])
        charges = torch.tensor([[1, 1]])
        numbers = torch.tensor([[1, 1]])

        with pytest.raises(ValueError, match="Unknown fragment type codes: \\[42\\]"):
            validate_fragment_annotation_fields(types, charges, numbers)

    def test_unknown_charge_code_raises(self):
        types = torch.tensor([[98, 121]])
        charges = torch.tensor([[1, 3]])
        numbers = torch.tensor([[1, 2]])

        with pytest.raises(ValueError, match="Unknown fragment charge codes: \\[3\\]"):
            validate_fragment_annotation_fields(types, charges, numbers)

    def test_mismatched_padding_masks_raise(self):
        types = torch.tensor([[98, -100]])
        charges = torch.tensor([[1, -100]])
        numbers = torch.tensor([[1, 255]])

        with pytest.raises(ValueError, match="padding masks must match"):
            validate_fragment_annotation_fields(types, charges, numbers)


class TestCollateValidatesFragmentFields:
    @staticmethod
    def _item(fragment_types):
        dataset = BaseSpectraDataset()
        dataset._columns = ["charge", "precursor_mz_observed", "sequence", "mods", "mod_sites", "nAA", "spec_idx"]
        row = {
            "charge": 2,
            "precursor_mz_observed": 400.0,
            "sequence": "PEP",
            "mods": "",
            "mod_sites": "",
            "nAA": 3,
            "spec_idx": 0,
        }
        peak_fields = {
            "fragment_types": np.array(fragment_types, dtype=np.int64),
            "fragment_charges": np.array([1, 2, 255], dtype=np.int64),
            "fragment_numbers": np.array([1, 2, 255], dtype=np.int64),
        }
        return dataset._build_item(row, np.array([100.0, 200.0, 300.0]), np.array([1.0, 0.5, 0.25]), peak_fields)

    def test_valid_fragment_batch_collates(self, alphabet):
        batch = Collator(alphabet)([self._item([98, 121, 255])])

        assert torch.equal(batch["fragment_types"], torch.tensor([[98, 121, 255]]))

    def test_invalid_fragment_code_raises_before_gpu(self, alphabet):
        with pytest.raises(ValueError, match="Unknown fragment type codes"):
            Collator(alphabet)([self._item([98, 42, 255])])
